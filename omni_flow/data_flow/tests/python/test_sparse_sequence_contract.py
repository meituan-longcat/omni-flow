"""Input sparsity contracts; output history is retained in full."""
import pytest
from pathlib import Path
import yaml

from omni_flow.data_flow.client.protocol.sequence_schema import (
    validate_sequence_storage_config,
)


@pytest.mark.parametrize("update", [
    {"request_cache_sparse_input_names": ["sequence_input_ids"]},
    {"request_cache_sparse_input_names": ["undeclared"]},
    {"request_cache_sparse_input_names": ["feature", "feature"]},
    {"request_cache_sparse_input_names": [{}]},
    {"request_cache_input_defaults": {"feature": 7}},
])
def test_storage_contract_rejects_unsafe_omission(update):
    config = dict(request_cache_input_names=["feature"], request_cache_output_names=["feature", "feedback"],
        request_cache_sparse_input_names=["feature"])
    config.update(update)
    with pytest.raises(ValueError):
        validate_sequence_storage_config(config)


def test_input_only_sparsity_does_not_authorize_feedback_omission():
    validate_sequence_storage_config(dict(
        request_cache_input_names=["feedback"], request_cache_output_names=["feedback"],
        request_cache_sparse_input_names=["feedback"]))


def _example_sparse_configs():
    examples = Path(__file__).resolve().parents[3] / "examples"

    def walk(value, location):
        if isinstance(value, dict):
            if "request_cache_sparse_input_names" in value:
                yield pytest.param(value, id=location)
            for key, child in value.items():
                yield from walk(child, f"{location}/{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from walk(child, f"{location}/{index}")

    for path in sorted(examples.rglob("config*.yaml")):
        yield from walk(yaml.safe_load(path.read_text()), str(path.relative_to(examples)))


@pytest.mark.parametrize("config", list(_example_sparse_configs()))
def test_example_sparse_declarations_preserve_identity_and_feedback(config):
    # YAML is a partial declaration: history-enabled backends and embedding
    # adapters register input_embs at startup. Runtime validation tests
    # above exercise the final schema; here audit every checked-in opt-in.
    from copy import deepcopy
    effective = deepcopy(config)
    for key in ("request_cache_input_names", "request_cache_output_names"):
        if "input_embs" not in effective.setdefault(key, []):
            effective[key].append("input_embs")
    validate_sequence_storage_config(effective)
    declared = {field.split(",", 1)[0] for field in config["request_cache_name_dtype_dim"]}
    declared.add("input_embs")
    assert set(config["request_cache_sparse_input_names"]) <= declared


@pytest.mark.parametrize("sample_fields", [["embedding"], ["codes", "condition"]])
def test_sample_input_schema_preserves_model_fields_without_forcing_embeddings(sample_fields):
    import torch
    from omni_flow.data_flow.client.protocol.sequence_schema import PersistedSequenceSchema
    fields = [(name, torch.float32, 8) for name in sample_fields]
    fields.append(("decoder_output", torch.int64, 4))
    schema = PersistedSequenceSchema.from_cache_info(fields,
        input_names=sample_fields, output_names=[*sample_fields, "decoder_output"],
        server_output_names=["decoder_output", sample_fields[0]],
        sample_input_names=sample_fields)
    # A field used by both downstream and the next forward must stay in history.
    assert schema.names == tuple(sample_fields)
    assert [(field.name, field.post_shape) for field in schema.fields] == [
        (name, (8,)) for name in sample_fields]


@pytest.mark.parametrize("inputs,outputs", [([], ["state"]), (["state"], [])])
def test_sample_input_schema_rejects_missing_phase_before_registration(inputs, outputs):
    import torch
    from omni_flow.data_flow.client.protocol.sequence_schema import PersistedSequenceSchema, SequenceSchemaError
    with pytest.raises(SequenceSchemaError, match="sample inputs must be declared"):
        PersistedSequenceSchema.from_cache_info([("state", torch.float32, 8)],
            input_names=inputs, output_names=outputs, server_output_names=[],
            sample_input_names=["state"])


def test_input_only_fields_keep_dense_history_defaults_on_generated_rows():
    import torch
    from omni_flow.data_flow.client.protocol.sequence_schema import PersistedSequenceSchema

    schema = PersistedSequenceSchema.from_cache_info(
        [("embedding", torch.float32, 4), ("prompt_stack", torch.float32, 12),
         ("input_mode", torch.int32, 1)],
        input_names=["embedding", "prompt_stack", "input_mode"],
        output_names=["embedding"], server_output_names=[],
        sample_input_names=["embedding"],
    )
    feedback = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    generated = schema.complete_tensors(
        {"embedding": feedback}, row_count=2, defaults={"input_mode": 3})
    assert generated["embedding"] is feedback
    torch.testing.assert_close(generated["prompt_stack"], torch.zeros(2, 12))
    torch.testing.assert_close(generated["input_mode"], torch.full((2, 1), 3, dtype=torch.int32))
    # Prompt fields retain their actual contents when replayed/written later.
    prompt_stack = torch.ones(2, 12)
    prompt_mode = torch.ones(2, 1, dtype=torch.int32)
    prompt = schema.complete_tensors(
        {"embedding": feedback, "prompt_stack": prompt_stack, "input_mode": prompt_mode},
        row_count=2, defaults={"input_mode": 3})
    assert prompt["prompt_stack"] is prompt_stack
    assert prompt["input_mode"] is prompt_mode
