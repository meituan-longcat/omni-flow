"""Startup/schema regressions; no model, SGLang runtime or service required."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from benchmark.framework.native.prepare_config import prepare
from benchmark.framework.native.startup import NativeMockStartup, NativeMockAdapter


def checkpoint(tmp_path):
    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(dict(num_hidden_layers=27, hidden_size=2048,
        kv_lora_rank=512, qk_rope_head_dim=64, vocab_size=102400, torch_dtype="bfloat16")))
    return path


def params(path):
    return dict(model_path=str(path), page_size=64, context_length=66048,
        native_mock=dict(layers=27, kv_width=576, hidden_size=2048, dtype="bfloat16", usable_pages=10000))


def test_checkpoint_geometry_drift_and_unsupported_topologies_fail(tmp_path):
    path = checkpoint(tmp_path)
    startup = NativeMockStartup()
    args, raw = startup.build_configuration(params(path))
    assert args.page_size == 64 and args.native_mock["usable_pages"] == 10000
    bad = params(path)
    bad["native_mock"]["kv_width"] += 1
    with pytest.raises(ValueError, match="MLA width"):
        startup.build_configuration(bad)
    for topology in ({"tp_size": 2}, {"pp_size": 2}, {"dp_size": 2}):
        with pytest.raises(ValueError, match="requires"):
            startup.prepare_backend_params(topology, master_addr=None, master_port=None)
    with pytest.raises(ValueError, match="one node"):
        startup.prepare_backend_params({}, master_addr=None, master_port=None, node_rank=0, node_world_size=2)


def test_resource_policy_refuses_non_token_groups():
    with pytest.raises(ValueError, match="window/state"):
        NativeMockAdapter.native_resource_policy([dict(kind="state_slots")])
    with pytest.raises(ValueError, match="disagree"):
        NativeMockAdapter.native_resource_policy([dict(kind="token_pages", group_id="full", components=[
            dict(layout=dict(tensor=dict(page_size=size))) for size in (64, 128)])])


@pytest.mark.parametrize("history", [False, True])
def test_derivative_preserves_real_entry_tensor_schema_and_graph_bytes(tmp_path, history):
    path = checkpoint(tmp_path)
    graph = tmp_path / "original-graph.py"
    graph.write_text("# actual production graph bytes retained\n")
    config = dict(llm=dict(backend_params=dict(model_path=str(path), page_size=64,
        request_cache_config=dict(request_cache_name_dtype_dim=["history_input_embs,bfloat16,${OMNI_FLOW_MODEL_HIDDEN_SIZE}"] if history else [],
            request_cache_input_names=["history_input_embs"] if history else [],
            request_cache_output_names=[], request_cache_server_output_names=[]))),
        entry=dict(preprocess=dict(processes=0), native_parser="entry.parse_text_request"))
    resource = dict(resources=dict(resource_groups=[dict(memory_manager=dict(global_params_cpu_radio=2), roles=[
        dict(name="llm", role_class="production.LlmBackend", ray_actor_options=dict(env_vars=dict(SGLANG_PLUGINS="old"))),
        dict(name="entry", role_class="production.Entry", ray_actor_options=dict(env_vars={}))])]))
    config_path, resource_path = tmp_path / "config.yaml", tmp_path / "resource.yaml"
    config_path.write_text(yaml.safe_dump(config))
    resource_path.write_text(yaml.safe_dump(resource))
    base = dict(config=str(config_path), resource=str(resource_path), graph=str(graph), history=history,
        expected=dict(usable_gpu_pages=10000), input_generation_in_ttft=history,
        random_dense_input=dict(dtype="bf16", width=2048) if history else None)
    base_path = tmp_path / "base-plan.json"
    base_path.write_text(json.dumps(base))
    output = tmp_path / "derived"
    plan = prepare(source=tmp_path, base_plan=base_path, checkpoint=path, output=output)
    derived = yaml.safe_load((output / "config.yaml").read_text())
    resources = yaml.safe_load((output / "resource.yaml").read_text())
    assert (output / "graph.py").read_bytes() == graph.read_bytes()
    assert derived["entry"] == config["entry"]
    roles = resources["resources"]["resource_groups"][0]["roles"]
    assert roles[1]["role_class"] == "production.Entry"
    assert roles[0]["role_class"] == "benchmark.framework.native.backend.Backend"
    assert "SGLANG_PLUGINS" not in roles[0]["ray_actor_options"]["env_vars"]
    assert derived["llm"]["backend_params"]["request_cache_config"]["request_cache_input_names"] == config["llm"]["backend_params"]["request_cache_config"]["request_cache_input_names"]
    if history:
        assert derived["llm"]["backend_params"]["request_cache_config"]["request_cache_name_dtype_dim"] == ["history_input_embs,bfloat16,2048"]
        assert "Host primary" in plan["history_storage"]
    assert not plan["sglang_requests"] and not plan["weights_loaded"]
    assert plan["input_generation_in_ttft"] == history


@pytest.mark.parametrize("stage_mask", ["none", "kv_resources"])
@pytest.mark.parametrize("stages_enabled", [False, True])
def test_actual_frozen_field_roles_bind_once_without_name_guessing(monkeypatch, stage_mask, stages_enabled):
    if stages_enabled:
        monkeypatch.setenv("OMNI_FLOW_BENCHMARK_GENERATE_STAGE", "graph")
    else:
        monkeypatch.delenv("OMNI_FLOW_BENCHMARK_GENERATE_STAGE", raising=False)
    import sys
    calls = {}

    class Mock:
        def __init__(self, control, **schema):
            calls["control"], calls["schema"] = control, schema
        def binding(self):
            return "typed-backend-binding"

    class Admission:
        def history_generate_service(self, *args, **kwargs):
            calls["service_args"], calls["service_kwargs"] = args, kwargs
            return "forward", "cancellation"
        def release_service(self):
            return "original-release"

    monkeypatch.setitem(sys.modules, "omni_flow_data_flow_v2_native", SimpleNamespace(NativeMockTokenBackend=Mock))
    adapter = NativeMockAdapter.__new__(NativeMockAdapter)
    adapter._control, adapter._mock, adapter._delay_ms = object(), None, 10
    adapter._stage_mask = stage_mask
    adapter.generate_admission = Admission()
    config = json.dumps(dict(identity_fields=["authored_tokens", "authored_content"],
        prompt_embedding_field="authored_latent",
        direct_inputs=[dict(name="authored_latent")],
        output_fields=[dict(name="output_only")], kv_bindings={"0":dict(page_size=64)}))
    provider = "provider" if stage_mask == "none" else None
    kwargs = dict(client="client", provider=provider, registry="registry", publications="publications",
        resources="resources", config_json=config)
    if stages_enabled and stage_mask != "none":
        with pytest.raises(ValueError, match="cannot combine"):
            adapter.native_generate_services(**kwargs)
        assert adapter._mock is None
        assert calls == {}
        return
    assert adapter.native_generate_services(**kwargs) == ("forward", "original-release", "cancellation")
    assert calls["schema"] == dict(delay_ms=10, identity_fields=("authored_tokens", "authored_content"), embedding_field="authored_latent", input_fields=["authored_latent"])
    assert calls["service_args"][:5] == ("client", provider, "registry", "publications", "resources")
    expected = json.loads(config)
    if stage_mask == "kv_resources":
        expected["kv_bindings"] = {}
    assert json.loads(calls["service_args"][5]) == expected
    assert json.loads(config)["kv_bindings"] == {"0":dict(page_size=64)}
    assert calls["service_args"][6] is None  # No SG RPC transport.
    assert calls["service_kwargs"] == dict(token_backend="typed-backend-binding",
        **({"benchmark_stages": True} if stages_enabled else {}))
    with pytest.raises(RuntimeError, match="already frozen"):
        adapter.native_generate_services(**kwargs)


def test_resource_mask_uses_native_optional_resource_contract_before_admission(tmp_path):
    from benchmark.framework.native.startup import without_kv_resources
    original = dict(kv_bindings={"0": {"page_size": 64}}, identity_fields=["tokens"],
        direct_inputs=[dict(name="tokens")], append_inputs=False, checkpoints={})
    changed = without_kv_resources(original, provider=None)
    assert changed == dict(original, kv_bindings={})
    assert original["kv_bindings"] == {"0": {"page_size": 64}}
    for patch in (dict(session_hold=True), dict(append_inputs=True), dict(checkpoints={"0": {}}), dict(completion_page_ids_output_field="pages"), dict(kv_capacity_output_field="capacity")):
        with pytest.raises(ValueError, match="no history"):
            without_kv_resources(dict(original, **patch), provider=None)
    with pytest.raises(ValueError, match="no history"):
        without_kv_resources(original, provider=object())
    with pytest.raises(ValueError, match="original KV"):
        without_kv_resources(dict(original, kv_bindings={}), provider=None)
    p = params(checkpoint(tmp_path))
    p["native_mock"]["stage_mask"] = "unknown"
    with pytest.raises(ValueError, match="stage_mask"):
        NativeMockStartup.build_configuration(p)
