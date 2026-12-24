"""Startup contract for shared dense text-input embedding facets; no model IO."""
import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.llm_backend import LlmBackend


def bind(host, prompt=None, business=None):
    return LlmBackend._input_embedding_lookup_hook(host, prompt, business)


def host(dtype=torch.bfloat16, width=2048, serving=None):
    calls = []

    class Admission:
        def embedding_service(self, resources, replicas, revision):
            calls.append(("embedding", resources, replicas, revision))
            return "original-embedding-capsule"

        def input_embedding_service(self, config_json, output, embedding, **verification):
            calls.append(("input", json.loads(config_json), output, embedding, verification))
            return "dense-business-capsule"

    resources = SimpleNamespace(export_output_service=lambda: "original-output-capsule")
    value = SimpleNamespace(
        config={"input_embedding_lookup": True}, _has_history_info=True,
        _history_schema=SimpleNamespace(fields=[SimpleNamespace(
            name="declared_embedding_axis", dtype=dtype, post_shape=(width,))]),
        input_embs_key="declared_embedding_axis",
        sequence_input_ids_key="declared_ids", sequence_hash_ids_key="declared_hashes",
        _runtime_model_config=SimpleNamespace(context_len=66048),
        _engine_adapter=SimpleNamespace(generate_admission=Admission(), data_parallel_size=2),
        memory_manager=SimpleNamespace(_resources=resources), _serving_binding=serving)
    return value, calls


def test_default_off_preserves_existing_business_service_without_resource_work():
    # No model/resources/schema attributes need to exist on the disabled path.
    original = object()
    assert bind(SimpleNamespace(config={}), object(), original) is original
    assert bind(SimpleNamespace(config={"input_embedding_lookup": False})) is None


def test_enabled_input_embedding_lookup_fails_after_history_info_removal():
    value, calls = host(torch.bfloat16, 2048, SimpleNamespace(request=11, epoch=7))
    with pytest.raises(ValueError, match="input_embedding_lookup has been removed"):
        bind(value)
    assert calls == []


@pytest.mark.parametrize("flag", [None, 1, "true", [], {}])
def test_non_boolean_setting_fails(flag):
    value, calls = host()
    value.config["input_embedding_lookup"] = flag
    with pytest.raises(ValueError, match="boolean"):
        bind(value)
    assert calls == []


@pytest.mark.parametrize("prompt,business", [(object(), None), (None, object())])
def test_existing_prompt_or_business_hook_is_never_overridden(prompt, business):
    value, calls = host()
    with pytest.raises(ValueError, match="conflicts"):
        bind(value, prompt, business)
    assert calls == []


def test_declared_scheduler_modalities_conflict_at_startup():
    value, calls = host()
    value.config["scheduler_multimodal_inputs"] = [{"source": "features"}]
    with pytest.raises(ValueError, match="multimodal"):
        bind(value)
    assert calls == []


@pytest.mark.parametrize("config", [dict(input_embedding_lookup_verify=True),
    dict(input_embedding_lookup=True, input_embedding_lookup_verify=1)])
def test_verification_requires_explicit_enabled_boolean_config(config):
    with pytest.raises(ValueError, match="verify"):
        bind(SimpleNamespace(config=config))


@pytest.mark.parametrize("case", ["no_history", "no_embedding", "integer", "non_matrix"])
def test_incompatible_storage_declarations_fail_before_service_binding(case):
    value, calls = host()
    if case == "no_history":
        value._has_history_info = False
    elif case == "no_embedding":
        value._history_schema.fields = []
    elif case == "integer":
        value._history_schema.fields[0].dtype = torch.int32
    else:
        value._history_schema.fields[0].post_shape = (2, 3)
    with pytest.raises(ValueError, match="history"):
        bind(value)
    assert calls == []
