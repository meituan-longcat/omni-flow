"""Framework schema contract for token-aligned ``history_info`` rows.

The compute adapters decide *what* a field means, while this module owns the
small piece of policy that must not drift between them: every model input and
every non-server output belongs to the atomic ``history_info`` schema. Explicit
sparse content descriptors may omit payload pages while retaining logical rows;
identity fields remain dense.

The schema is deliberately independent from KV page identity.  It describes
history row tensors only; opaque history storage page IDs must never be used as
KV content page IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, MutableMapping, Sequence, Tuple

import torch


__all__ = [
    "SequenceFieldSpec",
    "SequenceSchemaError",
    "PersistedSequenceSchema",
    "persisted_sequence_field_names",
    "next_decode_input_names",
    "validate_sequence_storage_config",
]


class SequenceSchemaError(ValueError):
    """The declared or materialized history schema is inconsistent."""


def sequence_row_count(value):
    """Logical length, including rows whose payload is deliberately absent."""
    return value["rows"] if isinstance(value, dict) and "segments" in value else len(value)


def slice_sequence_rows(value, start=0, end=None):
    size = sequence_row_count(value)
    start, end, _ = slice(start, end).indices(size)
    if not isinstance(value, dict):
        return value[start:end]
    segments = []
    for item in value["segments"]:
        offset, tensor = item["offset"], item["tensor"]
        left, right = max(start, offset), min(end, offset + len(tensor))
        if left < right:
            segments.append(dict(offset=left-start, tensor=tensor[left-offset:right-offset]))
    return {**value, "rows": max(0, end-start), "segments": segments}


def concat_segmented_sequence_rows(left, right):
    """Join sparse/dense payload views without filling absent payload rows."""
    template = left if isinstance(left, dict) else right
    def descriptor(value):
        if value is None:
            return {**template, "rows": 0, "segments": []}
        if isinstance(value, torch.Tensor):
            # Scalar persisted fields accept both [N] and [N, 1]. Match the
            # declared sparse schema using a view, as dense concatenation does.
            if value.ndim == 1 and tuple(template["post_shape"]) == (1,):
                value = value.reshape(-1, 1)
            value = dict(rows=len(value), dtype=str(value.dtype).removeprefix("torch."),
                         post_shape=list(value.shape[1:]),
                         segments=[dict(offset=0, tensor=value)] if len(value) else [])
        if (not isinstance(value, dict) or value["dtype"] != template["dtype"]
                or tuple(value["post_shape"]) != tuple(template["post_shape"])):
            raise SequenceSchemaError("cannot concatenate incompatible history row layouts")
        return value
    left, right = descriptor(left), descriptor(right)
    return {**template, "rows": left["rows"] + right["rows"],
            "segments": [dict(item) for item in left["segments"]] + [
                dict(offset=left["rows"]+item["offset"], tensor=item["tensor"])
                for item in right["segments"]]}


def sequence_payload_tensors(value):
    if isinstance(value, dict):
        return [item["tensor"] for item in value["segments"]]
    return [value] if isinstance(value, torch.Tensor) else []


def clone_sequence_rows(value):
    if isinstance(value, dict):
        return {**value, "segments": [dict(offset=item["offset"], tensor=item["tensor"].clone())
                                      for item in value["segments"]]}
    return value.clone() if isinstance(value, torch.Tensor) else list(value)


def _unique_names(values: Iterable[str], *, label: str) -> Tuple[str, ...]:
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise SequenceSchemaError(f"{label} must contain non-empty strings")
    if len(set(result)) != len(result):
        raise SequenceSchemaError(f"{label} contains duplicate fields")
    return result


def next_decode_input_names(config: Mapping[str, Any]) -> Tuple[str, ...]:
    """Derive sample-to-forward tensors from the shared history declaration.

    Native token IDs have their own engine relay; hashes are storage identity.
    Every other output also declared as an input must survive until consumed by
    the next forward, even if that forward subsequently derives a replacement.
    """
    if "request_cache_feedback_names" in config:
        raise SequenceSchemaError(
            "request_cache_feedback_names was removed; declare sampled next-step "
            "fields in request_cache_input_names and request_cache_output_names")
    inputs = _unique_names(
        config.get("request_cache_input_names", ()), label="input_names"
    )
    outputs = set(_unique_names(
        config.get("request_cache_output_names", ()), label="output_names"
    ))
    identity = {"sequence_input_ids", "sequence_hash_ids"}
    return tuple(name for name in inputs if name in outputs and name not in identity)


def persisted_sequence_field_names(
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
        raise SequenceSchemaError(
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


def validate_sequence_storage_config(config, *, identity_fields=("sequence_input_ids", "sequence_hash_ids")):
    """Validate explicit content semantics before any sequence resource is used."""
    identity = set(identity_fields)
    sparse = config.get("request_cache_sparse_input_names", [])
    if (not isinstance(sparse, list) or any(not isinstance(name, str) for name in sparse)
            or len(set(sparse)) != len(sparse) or identity & set(sparse)):
        raise ValueError("sparse inputs must name distinct non-identity fields")
    if set(sparse) - set(config.get("request_cache_input_names", ())):
        raise ValueError("sparse inputs must be declared input fields")
    defaults = config.get("request_cache_input_defaults", {})
    if any(defaults.get(name, 0) != 0 for name in sparse):
        raise ValueError("sparse current inputs require zero-default fields")


@dataclass(frozen=True)
class SequenceFieldSpec:
    """One token-aligned field in the atomic history storage group."""

    name: str
    dtype: torch.dtype
    post_shape: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise SequenceSchemaError("history field name must be non-empty")
        if not isinstance(self.dtype, torch.dtype):
            raise SequenceSchemaError(
                f"history field {self.name!r} dtype must be torch.dtype"
            )
        shape = tuple(self.post_shape)
        if not shape or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in shape
        ):
            raise SequenceSchemaError(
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
class PersistedSequenceSchema:
    """Validated, ordered schema shared by history readers and writers."""

    fields: Tuple[SequenceFieldSpec, ...]

    def __post_init__(self) -> None:
        fields = tuple(self.fields)
        if not fields:
            raise SequenceSchemaError("persisted history schema is empty")
        if any(not isinstance(field, SequenceFieldSpec) for field in fields):
            raise TypeError("history schema fields must be SequenceFieldSpec")
        names = tuple(field.name for field in fields)
        if len(set(names)) != len(names):
            raise SequenceSchemaError("persisted history schema has duplicates")
        object.__setattr__(self, "fields", fields)

    @classmethod
    def from_cache_info(
        cls,
        cache_info: Sequence[tuple[str, torch.dtype, int]],
        *,
        input_names: Iterable[str],
        output_names: Iterable[str],
        server_output_names: Iterable[str],
        sample_input_names: Iterable[str] = (),
    ) -> "PersistedSequenceSchema":
        input_names, output_names = tuple(input_names), tuple(output_names)
        sample_inputs = _unique_names(sample_input_names, label="history sample inputs")
        missing_inputs = set(sample_inputs) - set(input_names)
        missing_outputs = set(sample_inputs) - set(output_names)
        if missing_inputs or missing_outputs:
            raise SequenceSchemaError(
                "sample inputs must be declared as both model inputs and outputs: "
                f"missing inputs={sorted(missing_inputs)!r}, "
                f"missing outputs={sorted(missing_outputs)!r}"
            )
        selected = persisted_sequence_field_names(
            input_names, output_names, server_output_names
        )
        declared: dict[str, SequenceFieldSpec] = {}
        for entry in cache_info:
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise SequenceSchemaError(
                    "cache_info entries must be (name, dtype, dimension)"
                )
            name, dtype, dimension = entry
            if name in declared:
                raise SequenceSchemaError(
                    f"cache_info contains duplicate field {name!r}"
                )
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise SequenceSchemaError(
                    f"history field {name!r} dimension must be an integer"
                )
            declared[name] = SequenceFieldSpec(name, dtype, (dimension,))

        missing = [name for name in selected if name not in declared]
        if missing:
            raise SequenceSchemaError(
                f"persisted history fields have no storage spec: {missing!r}"
            )
        return cls(tuple(declared[name] for name in selected))

    @classmethod
    def from_specs(
        cls, specs: Iterable[SequenceFieldSpec]
    ) -> "PersistedSequenceSchema":
        return cls(tuple(specs))

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    def field(self, name: str) -> SequenceFieldSpec:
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
        sparse_defaults: Sequence[str] = (),
    ) -> MutableMapping[str, Any]:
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

        sparse_defaults = _unique_names(sparse_defaults, label="sparse defaults")
        if (set(sparse_defaults) - set(self.names)
                or set(sparse_defaults) & {"sequence_input_ids", "sequence_hash_ids"}):
            raise SequenceSchemaError("sparse defaults require registered non-identity fields")
        for name in sparse_defaults:
            default = torch.as_tensor(defaults.get(name, 0))
            if default.numel() != 1 or default.item() != 0:
                raise SequenceSchemaError("sparse absence requires the declared scalar zero default")
        unknown = set(values) - set(self.names)
        if unknown:
            raise SequenceSchemaError(
                f"history append contains non-persisted fields: {sorted(unknown)!r}"
            )

        result: dict[str, torch.Tensor] = {}
        for field in self.fields:
            value = values.get(field.name)
            expected_shape = field.value_shape(row_count)
            accepted_shapes = field.accepted_value_shapes(row_count)
            if isinstance(value, dict) and "segments" in value:
                if field.name in ("sequence_input_ids", "sequence_hash_ids"):
                    raise SequenceSchemaError("history identity fields cannot be sparse")
                if value.get("rows") != row_count:
                    raise SequenceSchemaError("segmented history logical row count differs")
                if value.get("dtype") != str(field.dtype).removeprefix("torch.") or tuple(value.get("post_shape", ())) != field.post_shape:
                    raise SequenceSchemaError("segmented history schema differs")
                previous = 0
                for segment in sorted(value["segments"], key=lambda item: item["offset"]):
                    offset, tensor = segment["offset"], segment["tensor"]
                    if (type(offset) is not int or offset < previous or not isinstance(tensor, torch.Tensor)
                            or tensor.dtype != field.dtype or tuple(tensor.shape) not in field.accepted_value_shapes(len(tensor))
                            or offset + len(tensor) > row_count):
                        raise SequenceSchemaError("invalid history tensor segment")
                    previous = offset + len(tensor)
                result[field.name] = value
                continue
            if value is not None:
                if not isinstance(value, torch.Tensor):
                    raise SequenceSchemaError(
                        f"history field {field.name!r} must be a tensor"
                    )
                if value.dtype != field.dtype:
                    raise SequenceSchemaError(
                        f"history field {field.name!r} dtype={value.dtype}; "
                        f"expected {field.dtype}"
                    )
                if tuple(value.shape) not in accepted_shapes:
                    raise SequenceSchemaError(
                        f"history field {field.name!r} shape={tuple(value.shape)}; "
                        f"expected one of {accepted_shapes}"
                    )
                result[field.name] = value
                continue

            if field.name in sparse_defaults:
                result[field.name] = dict(rows=row_count,
                    dtype=str(field.dtype).removeprefix("torch."),
                    post_shape=list(field.post_shape), segments=[])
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
                raise SequenceSchemaError(
                    f"history default {field.name!r} shape="
                    f"{tuple(default_tensor.shape)}; expected {field.post_shape}"
                )
            result[field.name] = default_tensor.view(
                (1, *field.post_shape)
            ).expand(default_shape).clone()
        return result
