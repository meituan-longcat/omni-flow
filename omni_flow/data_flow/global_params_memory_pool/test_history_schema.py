import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    HistoryFieldSpec,
    HistorySchemaError,
    PersistedHistorySchema,
    persisted_history_field_names,
)


def test_persisted_names_include_output_only_and_exclude_server_output():
    assert persisted_history_field_names(
        ["ids", "embs"], ["ids", "hashes", "tokens"], ["tokens"]
    ) == ("ids", "embs", "hashes")


def test_schema_from_cache_info_requires_every_persisted_field():
    with pytest.raises(HistorySchemaError, match="no storage spec"):
        PersistedHistorySchema.from_cache_info(
            [("ids", torch.int32, 1)],
            input_names=["ids"],
            output_names=["ids", "hashes"],
            server_output_names=[],
        )


def test_complete_tensors_materializes_scalar_and_vector_defaults():
    schema = PersistedHistorySchema.from_specs(
        [
            HistoryFieldSpec("ids", torch.int32, (1,)),
            HistoryFieldSpec("positions", torch.int64, (3,)),
        ]
    )
    result = schema.complete_tensors(
        {"ids": torch.tensor([4, 5], dtype=torch.int32)},
        2,
        defaults={"positions": [7, 8, 9]},
    )
    assert tuple(result["ids"].shape) == (2,)
    assert result["positions"].tolist() == [[7, 8, 9], [7, 8, 9]]


def test_width_one_field_accepts_natural_and_explicit_storage_axis():
    schema = PersistedHistorySchema.from_specs(
        [HistoryFieldSpec("ids", torch.int32, (1,))]
    )
    natural = schema.complete_tensors(
        {"ids": torch.tensor([1, 2], dtype=torch.int32)}, 2
    )
    explicit = schema.complete_tensors(
        {"ids": torch.tensor([[1], [2]], dtype=torch.int32)}, 2
    )
    assert tuple(natural["ids"].shape) == (2,)
    assert tuple(explicit["ids"].shape) == (2, 1)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"ids": [1, 2]}, "must be a tensor"),
        ({"ids": torch.tensor([1, 2])}, "dtype="),
        ({"ids": torch.ones(2, 2, dtype=torch.int32)}, "shape="),
        ({"ids": torch.ones(2, dtype=torch.int32), "server": torch.ones(2)},
         "non-persisted"),
    ],
)
def test_complete_tensors_rejects_noncanonical_rows(values, message):
    schema = PersistedHistorySchema.from_specs(
        [HistoryFieldSpec("ids", torch.int32, (1,))]
    )
    with pytest.raises(HistorySchemaError, match=message):
        schema.complete_tensors(values, 2)


def test_schema_rejects_server_name_not_declared_as_output():
    with pytest.raises(HistorySchemaError, match="not declared outputs"):
        persisted_history_field_names(["ids"], ["hashes"], ["tokens"])
