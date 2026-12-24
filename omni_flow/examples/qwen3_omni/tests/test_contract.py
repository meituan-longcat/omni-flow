import contextlib
import asyncio
import io
import json
from unittest.mock import AsyncMock
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)
from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.llm_backend import LlmBackend
from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderBatch
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RequestMeta, RoleImpl
from omni_flow.control_flow.sdk.role_lifecycle import HookOutcome, InterfaceCancelContext
from omni_flow.examples.qwen3_omni.role_impl.talker import (
    BRIDGE_FIELDS,
    normalize_bridge_frame,
)
from omni_flow.examples.qwen3_omni.role_impl.encoders import (
    DEEPSTACK_EMBEDS_KEY,
    IMAGE_GRID_THW_KEY,
    Qwen3OmniAudioEncoderHook,
    Qwen3OmniVisionEncoderHook,
    _PreparedVisual,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_CODEC_TOKEN_IDS_KEY,
    TALKER_INPUT_MODE_KEY,
    TALKER_MROPE_POSITIONS_KEY,
    TALKER_MROPE_DECODE_BASE_KEY,
    TALKER_THINKER_HIDDEN_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.talker import Qwen3OmniTalkerRole
from omni_flow.examples.qwen3_omni.role_impl.thinker import Qwen3OmniThinkerRole
from sglang.srt.integration.auxiliary_outputs import (
    _collect_compact_prefill_hidden_state,
    _use_compact_hidden_state_transport,
)


def _prompt_content():
    return {"binding": "test-model-v1", "output": "accept-hidden/bf16/mrope-v1", "ids": [1, 2, 3]}


@pytest.fixture
def lightweight_moe_constructor(monkeypatch):
    from sglang.srt.models import qwen3_moe

    calls = []

    class Backbone(torch.nn.Module):
        def __init__(self, config, quant_config, prefix):
            super().__init__()
            calls.append((type(self), config, quant_config, prefix))

    monkeypatch.setattr(qwen3_moe, "Qwen3MoeModel", Backbone)
    monkeypatch.setattr(qwen3_moe.Qwen3MoeForCausalLM, "model_cls", Backbone)
    monkeypatch.setattr(qwen3_moe, "get_parallel", lambda: SimpleNamespace(
        pp_group=object(), enable_dp_lm_head=False, attn_cp_size=1, moe_dp_size=1))
    monkeypatch.setattr(qwen3_moe, "ParallelLMHead", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(qwen3_moe, "LogitsProcessor", lambda config: torch.nn.Identity())
    return qwen3_moe, Backbone, calls


@pytest.mark.parametrize("custom", [False, True])
def test_moe_constructor_builds_selected_backbone_once(lightweight_moe_constructor, custom):
    qwen3_moe, Backbone, calls = lightweight_moe_constructor

    class CustomBackbone(Backbone):
        pass

    config = SimpleNamespace(vocab_size=8, hidden_size=4)
    quant = object()
    kwargs = {"language_model_cls": CustomBackbone} if custom else {}
    model = qwen3_moe.Qwen3MoeForCausalLM(config, quant, "outer", **kwargs)
    selected = CustomBackbone if custom else Backbone
    assert calls == [(selected, config, quant, "outer.model")]
    assert type(model.model) is selected
    assert model.config is config
    assert model.quant_config is quant


@pytest.mark.parametrize("accept_layer", [None, 7])
def test_thinker_constructs_only_deepstack_backbone(
    monkeypatch, lightweight_moe_constructor, accept_layer,
):
    from omni_flow.examples.qwen3_omni.role_impl.modeling import thinker as adapter
    _, Backbone, calls = lightweight_moe_constructor

    class DeepstackBackbone(Backbone):
        pass

    monkeypatch.setattr(adapter, "Qwen3MoeLLMModel", DeepstackBackbone)
    text = SimpleNamespace(vocab_size=8, hidden_size=4)
    thinker = SimpleNamespace(text_config=text, image_token_id=10,
                              audio_token_id=12,
                              vision_config=SimpleNamespace(deepstack_visual_indexes=[1, 3]))
    root = SimpleNamespace(thinker_config=thinker)
    if accept_layer is not None:
        root.talker_config = SimpleNamespace(accept_hidden_layer=accept_layer)
    quant = object()
    model = adapter.OmniQwen3OmniThinkerForCausalLM(
        root, quant_config=quant, prefix="outer",
    )
    assert calls == [(DeepstackBackbone, text, quant, "outer.model")]
    assert type(model.model) is DeepstackBackbone
    assert model.model.layers_to_capture == [24 if accept_layer is None else accept_layer]
    assert model.config is text
    assert model.thinker_config is model._omni_model_config is thinker
    assert model.multimodal_pad_token_ids == (10, 12)
    assert model.num_deepstack_embeddings == 2


@pytest.fixture
def lightweight_decoder_constructor(monkeypatch):
    from sglang.srt.models import qwen3_moe

    calls = []

    class Block(torch.nn.Module):
        def __init__(self, *, layer_id, config, prefix, quant_config=None):
            super().__init__()
            calls.append((type(self), layer_id, config, quant_config, prefix))

    class Attention(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

    monkeypatch.setattr(qwen3_moe, "Qwen3MoeSparseMoeBlock", Block)
    monkeypatch.setattr(qwen3_moe, "Qwen3MoeAttention", Attention)
    monkeypatch.setattr(qwen3_moe, "get_rope_config", lambda config: (10000, None))
    monkeypatch.setattr(qwen3_moe, "RMSNorm", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(qwen3_moe, "declare_attn", lambda: object())
    monkeypatch.setattr(qwen3_moe, "declare_ffn", lambda **k: SimpleNamespace(sparse=True))
    monkeypatch.setattr(qwen3_moe, "append_stages", lambda *a: (object(), object()))
    config = SimpleNamespace(hidden_size=4, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=2, rms_norm_eps=1e-6, attention_bias=False,
                              num_hidden_layers=2, vocab_size=8)
    return qwen3_moe, Block, calls, config


@pytest.mark.parametrize("custom", [False, True])
def test_decoder_constructs_selected_sparse_block_once(lightweight_decoder_constructor, custom):
    module, Block, calls, config = lightweight_decoder_constructor

    class CustomBlock(Block):
        pass

    quant = object()
    kwargs = {"sparse_moe_block_cls": CustomBlock} if custom else {}
    layer = module.Qwen3MoeDecoderLayer(config, 1, quant_config=quant, prefix="outer.layers.1", **kwargs)
    selected = CustomBlock if custom else Block
    assert calls == [(selected, 1, config, quant, "outer.layers.1.mlp")]
    assert type(layer.mlp) is selected


def test_talker_factory_constructs_each_sparse_block_once(
    monkeypatch, lightweight_moe_constructor, lightweight_decoder_constructor,
):
    from omni_flow.examples.qwen3_omni.role_impl.modeling import talker as adapter
    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as hf
    module, Block, calls, config = lightweight_decoder_constructor
    backbone_calls = []

    class Backbone(torch.nn.Module):
        def __init__(self, config, quant_config, prefix, decoder_layer_type=None):
            decoder_layer_type = decoder_layer_type or module.Qwen3MoeDecoderLayer
            super().__init__()
            backbone_calls.append((config, quant_config, prefix))
            assert callable(decoder_layer_type.stage_facts)
            self.layers = torch.nn.ModuleList([
                decoder_layer_type(config=config, layer_id=i, quant_config=quant_config,
                                   prefix=f"{prefix}.layers.{i}")
                for i in range(config.num_hidden_layers)
            ])

    class TalkerBlock(Block):
        pass

    config.rope_scaling = {"interleaved": True}
    predictor = SimpleNamespace(layer_types=["full_attention"], num_hidden_layers=1,
                                num_key_value_heads=1, head_dim=2)
    talker = SimpleNamespace(text_config=config, code_predictor_config=predictor,
                              num_code_groups=2, codec_eos_token_id=3)
    root = SimpleNamespace(talker_config=talker)
    monkeypatch.setattr(module, "Qwen3MoeModel", Backbone)
    monkeypatch.setattr(adapter, "Qwen3MoeModel", Backbone, raising=False)
    monkeypatch.setattr(adapter, "_TalkerSparseMoeBlock", TalkerBlock)
    monkeypatch.setattr(adapter, "_ResizeMLP", lambda config: torch.nn.Identity())
    monkeypatch.setattr(adapter, "_ThinkerEmbeddingRows", lambda path: object())
    monkeypatch.setattr(adapter.AutoConfig, "from_pretrained", lambda *a, **k: root)
    monkeypatch.setattr(adapter, "get_model",
                        lambda: SimpleNamespace(model_path="unused", max_running_requests=2))
    monkeypatch.setattr(hf, "Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration",
                        lambda config: torch.nn.Identity())
    quant = object()
    model = adapter.OmniQwen3OmniTalkerForCausalLM(config, quant_config=quant, prefix="outer")
    assert backbone_calls == [(config, quant, "outer.model")]
    assert calls == [(TalkerBlock, i, config, quant, f"outer.model.layers.{i}.mlp")
                     for i in range(2)]
    assert all(type(layer.mlp) is TalkerBlock for layer in model.model.layers)
    assert all(type(layer.self_attn) is adapter._ContiguousMropeAttention
               for layer in model.model.layers)
    assert config.rope_scaling["mrope_interleaved"] is True
    assert model.talker_config is talker


def test_talker_sparse_block_preserves_quantization_for_both_experts(monkeypatch):
    from omni_flow.examples.qwen3_omni.role_impl.modeling import talker as adapter
    calls = []

    def routed_init(self, **kwargs):
        torch.nn.Module.__init__(self)
        calls.append(("routed", kwargs))

    def shared_init(**kwargs):
        calls.append(("shared", kwargs))
        return torch.nn.Identity()

    monkeypatch.setattr(adapter.Qwen3MoeSparseMoeBlock, "__init__", routed_init)
    monkeypatch.setattr(adapter, "Qwen3MoeMLP", shared_init)
    config = SimpleNamespace(hidden_size=4, shared_expert_intermediate_size=8,
                              hidden_act="silu")
    quant = object()
    block = adapter._TalkerSparseMoeBlock(
        layer_id=1, config=config, prefix="outer.layers.1.mlp", quant_config=quant,
    )
    assert calls == [
        ("routed", dict(layer_id=1, config=config, quant_config=quant,
                        prefix="outer.layers.1.mlp")),
        ("shared", dict(hidden_size=4, intermediate_size=8, hidden_act="silu",
                        quant_config=quant, reduce_results=False,
                        prefix="outer.layers.1.mlp.shared_expert")),
    ]
    assert block.shared_expert_gate.weight.shape == (1, 4)


def _frame(**updates):
    value = {
        "talker_prompt_ids": torch.tensor([1, 2, 3]),
        "talker_prompt_hidden_states": torch.zeros(3, 4),
        "talker_prompt_mrope_positions": torch.arange(9).reshape(3, 3),
        "talker_prompt_content": json.dumps(_prompt_content()),
        "talker_prompt_start_len": 0,
        "talker_history": "{}",
        "talker_input_ids": torch.tensor([4, 5]),
        "bridge_sequence_no": 0,
        "bridge_is_final": False,
        "bridge_generation_id": "generation-1",
        "talker_max_new_tokens": 64,
        "talker_sampling_params": '{"temperature": 0.9}',
        "talker_input_extra_infos": json.dumps({"voice": "Ethan"}),
    }
    value.update(updates)
    if int(value["bridge_sequence_no"]) > 0:
        for name in (
            "talker_prompt_ids",
            "talker_prompt_hidden_states",
            "talker_prompt_mrope_positions",
            "talker_prompt_content", "talker_prompt_start_len", "talker_history",
        ):
            if name not in updates:
                value[name] = None
    return value


def test_expanded_bridge_is_complete_and_row_aligned():
    normalized = normalize_bridge_frame(_frame())
    assert set(BRIDGE_FIELDS).issubset(normalized)
    assert normalized["bridge_row_count"] == 2
    assert normalized["talker_sampling_params"] == {"temperature": 0.9}


def test_bridge_rejects_prompt_hidden_state_mismatch():
    with pytest.raises(ValueError, match="prompt_hidden_states"):
        normalize_bridge_frame(
            _frame(talker_prompt_hidden_states=torch.zeros(2, 4))
        )


def test_bridge_accepts_empty_terminal_delta():
    normalized = normalize_bridge_frame(
        _frame(
            talker_input_ids=None,
            bridge_is_final=True,
            bridge_sequence_no=3,
        )
    )
    assert normalized["bridge_row_count"] == 0


def test_bridge_rejects_repeated_prompt_on_delta():
    with pytest.raises(ValueError, match="must not repeat prompt tensors"):
        normalize_bridge_frame(
            _frame(bridge_sequence_no=1, talker_prompt_ids=torch.tensor([1]))
        )








def _resolved_hidden(req):
    from omni_flow.compute_flow.llm.engine_outputs import resolve_outputs
    return resolve_outputs(req.hidden_states,
        req.input_extra_infos["omni_flow"]["native_auxiliary_outputs"]["output_tensors"], "hidden_states")


def _hidden_req(*, extend_input_len, compact, return_hidden_states=True):
    return SimpleNamespace(
        extend_input_len=extend_input_len,
        hidden_states=[],
        return_hidden_states=return_hidden_states,
        input_extra_infos={
            "_omni_compact_hidden_state_transport": compact,
            "omni_flow": {"native_auxiliary_outputs": {
                "rank": 0, "frontiers": {},
                "output_tensors": {"hidden_states": torch.empty(17000, 1)}}},
        },
    )




def test_entry_declares_shared_native_pcm_output(monkeypatch):
    from omni_flow.examples.qwen3_omni.entry import Qwen3OmniEntry
    from omni_flow.compute_flow.entry.entry import EntryImpl
    captured = {}
    monkeypatch.setattr(EntryImpl, "__init__", lambda self, **kwargs: setattr(self, "memory_manager", SimpleNamespace()))
    monkeypatch.setattr(Qwen3OmniEntry, "bind_rust_implementation", lambda *args: object())
    monkeypatch.setattr(Qwen3OmniEntry, "_realtime", object())
    monkeypatch.setattr(Qwen3OmniEntry, "start_outer_http", lambda self, **kwargs: None)
    def prepared(self, prepare, **kwargs):
        captured.update(kwargs)
        return prepare
    monkeypatch.setattr(Qwen3OmniEntry, "prepared_chat_http", prepared)
    Qwen3OmniEntry("unused", {})
    assert "materialize" not in captured
    assert captured["chat_options"]["pcm_output"] == {
        "input": "audio_parts", "output": "audio", "sample_rate_field": "sample_rate",
        "default_sample_rate": 24000,
    }


def test_entry_does_not_manage_model_session_cache_lifecycle():
    entry = Path(__file__).parents[1] / "entry.py"
    source = entry.read_text(encoding="utf-8")
    assert "GRAPH_HTTP_SESSION_PAGE_NAMES" not in source
    assert "release_global_cache" not in source


def test_bridge_derives_phase_instead_of_transmitting_it():
    assert normalize_bridge_frame(_frame())["bridge_phase"] == "init"
    assert normalize_bridge_frame(
        _frame(bridge_sequence_no=2)
    )["bridge_phase"] == "delta"
    assert normalize_bridge_frame(
        _frame(bridge_sequence_no=3, bridge_is_final=True)
    )["bridge_phase"] == "final"








# Natural completion now exercises native generate + scheduler protocol + MM in
# test_native_sequence_generate.HistorySequenceTest.test_native_generate_thinker_business_terminal,
# including hidden output arriving after the sampled-token frame.

# Oversized token-delta assertions now exercise the native service and MM in
# test_native_sequence_generate.HistorySequenceTest.test_native_qwen_thinker_splits_oversized_backend_delta.


def test_graph_declares_model_owned_prefix_namespaces_and_explicit_bridge():
    graph = Path(__file__).parents[1] / "graph.py"
    source = graph.read_text(encoding="utf-8")
    for owner in ("thinker", "talker"):
        assert (
            f"{owner}_kv_cache = GlobalParameters(\n"
            '    equivalent="kv_cache",'
        ) in source
    assert "bridge_history" not in source
    assert "history_info = GlobalParameters()" not in source
    assert "kv_cache = GlobalParameters()" not in source
    assert "session_id_suffix" not in source
    assert "context(" not in source
    assert "TalkerBridge" not in source
    for removed in (
        "thinker_embeddings",
        "thinker_hidden_states",
        "tts_bos_embedding",
        "tts_eos_embedding",
        "tts_pad_embedding",
    ):
        assert removed not in source
    for field in BRIDGE_FIELDS:
        assert field in source
    assert "finish_flags_or=" not in source
    assert "thinker_finish" not in source
    assert "audio_disabled_finish" not in source
    assert "decoder_finish" in source
    assert "decoder_done" not in source
    assert 'output_name_map={"decoder_metadata": "codec_decoder_metadata"}' in source
    assert "wait_outputs_or=" in source
    assert "audio_disabled_done" not in source


def test_thinker_llm_uses_only_pure_text_sglang_classes():
    model = Path(__file__).parents[1] / "role_impl" / "modeling" / "thinker.py"
    source = model.read_text(encoding="utf-8")
    assert "from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM" in source
    assert "from sglang.srt.models.qwen3_vl_moe import Qwen3MoeLLMModel" in source
    from omni_flow.examples.qwen3_omni.role_impl.modeling.thinker import OmniQwen3OmniThinkerForCausalLM
    from omni_flow.compute_flow.llm.modeling_base import MultimodalEmbeddingOverlayMixin
    assert issubclass(OmniQwen3OmniThinkerForCausalLM, MultimodalEmbeddingOverlayMixin)
    assert "Qwen3OmniMoeForConditionalGeneration" not in source
    assert "Qwen3OmniMoeThinkerForConditionalGeneration" not in source


def test_thinker_role_directly_reuses_compute_flow_sglang_backend():
    role = Path(__file__).parents[1] / "role_impl" / "thinker.py"
    source = role.read_text(encoding="utf-8")
    assert "from omni_flow.compute_flow.llm.llm_backend import LlmBackend" in source
    assert issubclass(Qwen3OmniThinkerRole, LlmBackend)
    assert "omni_flow.examples.qwen3_vl" not in source


def test_thinker_and_talker_are_distinct_autoregressive_models():
    role_dir = Path(__file__).parents[1] / "role_impl"
    thinker_role = (role_dir / "thinker.py").read_text(encoding="utf-8")
    thinker_model = (role_dir / "modeling" / "thinker.py").read_text(
        encoding="utf-8"
    )
    talker_role = (role_dir / "talker.py").read_text(encoding="utf-8")
    talker_model = (role_dir / "modeling" / "talker.py").read_text(
        encoding="utf-8"
    )

    assert issubclass(Qwen3OmniThinkerRole, LlmBackend)
    assert "Qwen3MoeForCausalLM" in thinker_model
    assert "class Qwen3OmniTalkerRole(TtsSglangBackend):" in talker_role
    from omni_flow.examples.qwen3_omni.role_impl.modeling.talker import OmniQwen3OmniTalkerForCausalLM
    from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
    assert issubclass(OmniQwen3OmniTalkerForCausalLM, Qwen3MoeForCausalLM)
    assert "DynamicCache" not in talker_role


def test_visual_recompute_fields_are_persisted_in_request_cache():
    from omni_flow.examples.qwen3_omni.role_impl.thinker import Qwen3OmniThinkerRole
    from omni_flow.examples.qwen3_omni.role_impl.layout import (
        DEEPSTACK_EMBEDS_KEY, deepstack_layer_keys,
    )
    role = object.__new__(Qwen3OmniThinkerRole)
    role.model_config = {"vision_config": {"deepstack_visual_indexes": [0, 1, 2]}}
    config = {"request_cache_name_dtype_dim": [f"{DEEPSTACK_EMBEDS_KEY},bfloat16,24"],
              "request_cache_input_names": [DEEPSTACK_EMBEDS_KEY],
              "request_cache_output_names": [DEEPSTACK_EMBEDS_KEY]}
    role._configure_request_cache_config(config, model_hidden_size=8, model_dtype="bfloat16")
    layers = deepstack_layer_keys(3)
    for name in layers:
        assert f"{name},bfloat16,8" in config["request_cache_name_dtype_dim"]
        assert name in config["request_cache_input_names"]
        assert name in config["request_cache_sparse_input_names"]
        assert name not in config["request_cache_output_names"]
    assert DEEPSTACK_EMBEDS_KEY not in config["request_cache_input_names"]






def test_talker_uses_global_paged_kv_and_preserves_recompute_inputs():
    role = Path(__file__).parents[1] / "role_impl" / "talker.py"
    model = Path(__file__).parents[1] / "role_impl" / "modeling" / "talker.py"
    role_source = role.read_text(encoding="utf-8")
    model_source = model.read_text(encoding="utf-8")
    assert "class Qwen3OmniTalkerRole(TtsSglangBackend):" in role_source
    assert "_wrap_local_join_inputs" not in role_source
    # Packed-row/rollback semantics are exercised by the native MM service
    # tests; this boundary verifies the production role uses the shared backend.
    instance = object.__new__(Qwen3OmniTalkerRole)
    instance.config = {}
    LlmBackend._validate_native_generate_contract(instance)
    assert "_native_business_hook" in vars(Qwen3OmniTalkerRole)
    from omni_flow.examples.qwen3_omni.role_impl.modeling.talker import OmniQwen3OmniTalkerForCausalLM
    from omni_flow.examples.qwen3_omni.role_impl.talker_inputs import TalkerRequestInputs
    assert OmniQwen3OmniTalkerForCausalLM.sample is TalkerRequestInputs.sample
    assert OmniQwen3OmniTalkerForCausalLM.fill_input_buffer_decode is TalkerRequestInputs.fill_input_buffer_decode


def test_graph_uses_one_public_generate_for_each_autoregressive_role():
    import ast

    graph = ast.parse((Path(__file__).parents[1] / "graph.py").read_text())
    for owner, cls in (("thinker", Qwen3OmniThinkerRole), ("talker", Qwen3OmniTalkerRole)):
        calls = [node for node in ast.walk(graph) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute)
                 and isinstance(node.func.value, ast.Name)
                 and node.func.value.id == owner]
        assert [node.func.attr for node in calls if node.func.attr != "parse_request"] == ["generate"]
        generate = next(node for node in calls if node.func.attr == "generate")
        config = next(item.value for item in generate.keywords if item.arg == "config")
        assert ast.literal_eval(config)["assemble_input"] is True
        # generate/cancel are strong native bindings installed on the instance,
        # not inherited Python methods. Reject any remaining business override.
        instance = object.__new__(cls)
        instance.config = {}
        LlmBackend._validate_native_generate_contract(instance)
        assert "generate" not in vars(cls)
        assert "cancel_generate" not in vars(cls)
        assert not hasattr(cls, "join_input")
        assert not hasattr(cls, "merge_input")






def test_talker_runtime_enables_interleaved_mrope_and_drops_thinker_eos():
    root = Path(__file__).parents[1]
    config = (root / "config.yaml").read_text(encoding="utf-8")
    text_config = (root / "role_impl" / "talker_text_config.json").read_text(
        encoding="utf-8"
    )
    role = (root / "role_impl" / "talker.py").read_text(encoding="utf-8")
    assert "mrope_interleaved: true" in config
    assert '"mrope_interleaved": true' in text_config
    model = (root / "role_impl/modeling/talker.py").read_text()
    assert 'rope_scaling["mrope_interleaved"]' in model
    assert 'rope_scaling.get("interleaved", False)' in model
    assert "class _TalkerSparseMoeBlock(Qwen3MoeSparseMoeBlock)" in model
    assert "self.shared_expert_gate" in model
    from omni_flow.examples.qwen3_omni.role_impl.modeling.talker import OmniQwen3OmniTalkerForCausalLM
    from omni_flow.examples.qwen3_omni.role_impl.talker_inputs import TalkerRequestInputs
    assert OmniQwen3OmniTalkerForCausalLM._feedback_generation_steps is TalkerRequestInputs._feedback_generation_steps


def test_talker_request_cache_yaml_is_self_contained():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    expected = complete_tts_request_cache_config(
        hidden_size=1024, audio_code_width=16
    )
    expected["request_cache_name_dtype_dim"].append(
        "qwen3_omni_talker_mrope_positions,int64,3"
    )
    expected["request_cache_name_dtype_dim"].extend(
        [
            "qwen3_omni_talker_thinker_token_ids,int32,1",
            "qwen3_omni_talker_thinker_hidden,bfloat16,2048",
            "qwen3_omni_talker_codec_token_ids,int32,1",
            "qwen3_omni_talker_input_mode,int32,1",
        ]
    )
    expected["request_cache_input_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    expected["request_cache_input_names"].extend(
        [
            "qwen3_omni_talker_thinker_token_ids",
            "qwen3_omni_talker_thinker_hidden",
            "qwen3_omni_talker_codec_token_ids",
            "qwen3_omni_talker_input_mode",
        ]
    )
    expected["request_cache_output_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    expected["request_cache_input_defaults"] = {
        "qwen3_omni_talker_input_mode": 3
    }

    assert config["talker"]["backend_params"]["request_cache_config"] == expected


def test_talker_schema_does_not_hide_missing_authored_mrope():
    role = object.__new__(Qwen3OmniTalkerRole)
    role.sequence_input_ids_key = "sequence_input_ids"
    role.sequence_hash_ids_key = "sequence_hash_ids"
    role.input_embs_key = "input_embs"
    role.audio_code_width = 16
    role._thinker_hidden_size = 2048
    role.server_args = SimpleNamespace(
        json_model_override_args={"hidden_size": 1024}
    )
    runtime_config = complete_tts_request_cache_config(
        hidden_size=1024, audio_code_width=16
    )
    runtime_config["request_cache_name_dtype_dim"].append(
        "qwen3_omni_talker_mrope_positions,int64,3"
    )
    runtime_config["request_cache_input_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    runtime_config["request_cache_output_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    role._authored_tts_request_cache_config = complete_tts_request_cache_config(
        hidden_size=1024, audio_code_width=16
    )

    with pytest.raises(ValueError, match="qwen3_omni_talker_mrope_positions"):
        role._configure_request_cache_config(
            runtime_config,
            model_hidden_size=1024,
            model_dtype="bfloat16",
        )


def test_audio_compile_dispatches_variable_packed_layouts_to_eager():
    calls = []

    def eager(hidden_states, sequence_lengths):
        calls.append(("eager", tuple(sequence_lengths)))
        return hidden_states + 1

    def compiled(hidden_states, sequence_lengths):
        calls.append(("compiled", tuple(sequence_lengths)))
        return hidden_states + 2

    forward = Qwen3OmniAudioEncoderHook._shape_dispatched_packed_transformer(
        eager,
        compiled,
        expected_shape=(13, 4),
        expected_lengths=(13,),
    )

    exact = forward(torch.zeros(13, 4), (13,))
    variable = forward(torch.zeros(26, 4), (13, 13))

    assert calls == [("compiled", (13,)), ("eager", (13, 13))]
    assert torch.all(exact == 2)
    assert torch.all(variable == 1)


def test_audio_decoder_orphan_state_cleanup_is_bounded():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    backend = config["audio_decoder"]["backend_params"]

    assert backend["state_ttl_seconds"] == 60.0
    assert backend["state_sweep_interval_seconds"] == 1.0


def test_graph_parses_and_compiles():
    graph = Path(__file__).parents[1] / "graph.py"
    with contextlib.redirect_stdout(io.StringIO()):
        parser = GraphParser(str(graph), cur_role=None)
        parsed = parser.structured_graph
    compiled = compile_graph(parsed)
    assert compiled is not None
    assert set(parsed.roles) == {
        "audio_decoder",
        "audio_encoder",
        "entry",
        "talker",
        "thinker",
        "vision_encoder",
    }
    scopes = {
        tuple(sorted(roles)): set(names)
        for names, roles in parser.get_reachable_global_param_groups(
            "entry", "chat"
        )
    }
    assert scopes[("thinker",)] == {
        "thinker_kv_cache",
    }
    assert scopes[("talker",)] == {
        "talker_kv_cache",
    }

    thinker_bindings = {
        gp.params.equivalent: gp.name
        for node in parsed.interface_nodes.values()
        if node.role == "thinker"
        for gp in node.global_parameters
    }
    talker_bindings = {
        gp.params.equivalent: gp.name
        for node in parsed.interface_nodes.values()
        if node.role == "talker"
        for gp in node.global_parameters
    }
    assert thinker_bindings == {
        "kv_cache": "thinker_kv_cache",
    }
    assert talker_bindings == {
        "kv_cache": "talker_kv_cache",
    }
    assert set(thinker_bindings.values()).isdisjoint(talker_bindings.values())


def test_host_history_registration_uses_the_qualified_mr_size():
    root = Path(__file__).parents[1]
    resource = yaml.safe_load((root / "resource.yaml").read_text(encoding="utf-8"))
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]

    assert "hbm_capacity_gb" not in memory
    assert "transfer_engine_chunk_size_limit_gb" not in memory
    assert memory["native_device_tmp_gb"] == 4
    assert memory["cpu_capacity_gb"] == 12


def test_kv_capacity_wait_keeps_physical_transfer_deadline():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((root / "resource.yaml").read_text(encoding="utf-8"))
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]

    assert "offload_timeout_s" not in memory
    for role in ("thinker", "talker"):
        assert "kv_allocation_timeout" not in config[role]["backend_params"]


def test_llm_cache_capacity_is_profiled_with_separate_context_limits():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))

    for role in ("thinker", "talker"):
        backend = config[role]["backend_params"]
        assert backend["mem_fraction_static"] == (0.85 if role == "thinker" else 0.70)
    assert config["thinker"]["backend_params"]["tensor_parallel_size"] == 1
    assert "max_total_tokens" not in config["thinker"]["backend_params"]
    assert config["thinker"]["backend_params"]["context_length"] == 65536
    assert "max_total_tokens" not in config["talker"]["backend_params"]
    assert config["thinker"]["backend_params"]["disable_radix_cache"] is True
    assert config["thinker"]["backend_params"]["chunked_prefill_size"] == 16384
    assert "interface_execution" not in config["thinker"]
    assert "disable_radix_cache" not in config["talker"]["backend_params"]
    assert "live_generation_input" not in config["thinker"]["backend_params"]
    assert "live_generation_input" not in config["talker"]["backend_params"]


def test_resource_layout_keeps_talker_and_audio_encoder_together():
    from omni_flow.deploy.launch.config import _compute_group_layout

    root = Path(__file__).parents[1]
    resource = yaml.safe_load((root / "resource.yaml").read_text(encoding="utf-8"))
    group = resource["resources"]["resource_groups"][0]
    for role in group["roles"]:
        role["resource"].setdefault("accelerator", 0)
        role["resource"].setdefault("nodes", 1)
        role["resource"].setdefault("layer", 0)
    layout = _compute_group_layout(group)
    assert layout["role_slices"]["thinker"] == [[0]]
    assert layout["role_slices"]["talker"] == [[1]]
    assert layout["role_slices"]["audio_encoder"] == [[1]]


def test_vision_split_declares_large_outputs_on_the_encoder_device():
    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.device = torch.device("cuda:0")
    hook.deepstack_layers = 3
    prepared = _PreparedVisual(
        modality="image",
        pixels=torch.empty(1),
        grid=torch.tensor([[1, 2, 2]]),
    )
    batch = VisionEncoderBatch(
        tensors={},
        token_lengths=torch.tensor([1]),
        metadata={"prepared": [prepared]},
    )

    result = hook.split(
        {
            "image_embeds": torch.ones(1, 4),
            "deepstack_visual_embeds_image": torch.ones(1, 12),
        },
        batch,
    )[0]

    assert declared_output_device(result.embedding) == "cuda:0"
    assert declared_output_device(result.auxiliary[DEEPSTACK_EMBEDS_KEY]) == "cuda:0"
    assert declared_output_device(result.auxiliary[IMAGE_GRID_THW_KEY]) is None


def test_video_prepare_uses_shared_bounded_preprocessor(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"fixture")
    decoded = torch.zeros(4, 3, 8, 8)
    metadata = object()
    preprocess_calls = []
    calls = []

    class Processor:
        video_token = "<|video_pad|>"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return {
                "pixel_values_videos": torch.zeros(4, 3),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
                "video_second_per_grid": [0.5],
            }

    class VideoPreprocessor:
        def process(self, processor, payload, options):
            preprocess_calls.append((payload, options))
            return processor(
                text=[processor.video_token],
                videos=[decoded],
                video_metadata=[metadata],
                do_sample_frames=False,
                return_tensors="pt",
            )

    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.processor = Processor()
    hook.video_preprocessor = VideoPreprocessor()
    hook.config = {"video_fps": 2.0, "video_max_frames": 20}
    prepared = hook.prepare(str(video), {"modality": "video"})

    assert preprocess_calls == [
        (str(video), {"fps": 2.0, "max_frames": 20})
    ]
    assert len(calls) == 1
    assert calls[0]["videos"] == [decoded]
    assert calls[0]["video_metadata"] == [metadata]
    assert calls[0]["do_sample_frames"] is False
    assert "fps" not in calls[0]
    assert "max_frames" not in calls[0]
    assert prepared.modality == "video"
    assert prepared.grid.tolist() == [[1, 2, 2]]
    assert prepared.second_per_grid_ts.tolist() == [0.5]


def test_video_prepare_preserves_explicit_request_sampling_options(
    monkeypatch, tmp_path
):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"fixture")
    calls = []

    class Processor:
        video_token = "<|video_pad|>"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return {
                "pixel_values_videos": torch.zeros(4, 3),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
                "video_second_per_grid": [2.0],
            }

    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.processor = Processor()
    seen_options = []

    class VideoPreprocessor:
        def process(self, processor, payload, options):
            seen_options.append(options)
            return processor(
                text=[processor.video_token],
                videos=[torch.zeros(4, 3, 8, 8)],
                video_metadata=[object()],
                do_sample_frames=False,
                return_tensors="pt",
            )

    hook.video_preprocessor = VideoPreprocessor()
    hook.config = {"video_fps": 2.0, "video_max_frames": 20}
    hook.prepare(
        str(video),
        {"modality": "video", "fps": 1.0, "max_frames": 16},
    )

    assert seen_options == [{"fps": 1.0, "max_frames": 16}]
    assert "fps" not in calls[0]
    assert "max_frames" not in calls[0]


@pytest.mark.parametrize("timing_key", ["video_second_per_grid", "second_per_grid_ts"])
@pytest.mark.parametrize("payload, sampling", [
    ("video", {"nframes": 4}),
    ({"url": "video", "nframes": 4}, {}),
    ({"video_url": {"url": "video", "num_frames": 4}}, {}),
])
def test_video_prepare_preserves_fixed_frame_count_and_timing(timing_key, payload, sampling):
    seen = []

    class Preprocessor:
        def process(self, processor, payload, options):
            assert payload == "video"
            seen.append(options)
            return {"pixel_values_videos": torch.zeros(4, 3),
                    "video_grid_thw": torch.tensor([[2, 2, 2]]),
                    timing_key: [3.0]}

    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.processor = None
    hook.video_preprocessor = Preprocessor()
    hook.config = {"video_fps": 2.0, "video_max_frames": 20}
    prepared = hook.prepare(payload, {"modality": "video", **sampling})
    assert seen == [{"nframes": 4}]
    assert prepared.second_per_grid_ts.tolist() == [3.0]


@pytest.mark.parametrize("timing", [None, [], [0.0], [float("nan")], [1.0, 2.0]])
def test_video_prepare_rejects_missing_or_invalid_timing(timing):
    class Preprocessor:
        def process(self, processor, payload, options):
            return {"pixel_values_videos": torch.zeros(4, 3),
                    "video_grid_thw": torch.tensor([[2, 2, 2]]),
                    "video_second_per_grid": timing}

    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.processor = None
    hook.video_preprocessor = Preprocessor()
    hook.config = {}
    with pytest.raises(ValueError, match="temporal grid spacing"):
        hook.prepare("video", {"modality": "video"})


# Prefix selection and message-boundary cases moved to native/lib.rs
# migrated_python_prefix_and_boundary_cases; real MM/wire coverage lives in
# test_native_sequence_generate.test_native_prompt_talker_cursor_and_prefix.






def test_native_thinker_startup_binds_capture_and_prompt_contract(monkeypatch):
    role = object.__new__(Qwen3OmniThinkerRole)
    role.config = {}
    role.model_config = {"talker_config": {"accept_hidden_layer": 17}}
    captured = []
    monkeypatch.setattr(LlmBackend, "_install_native_generate", lambda self: captured.append(dict(self.config)))
    role._install_native_generate()
    assert captured[0]["scheduler_options"]["return_hidden_states"] == "all"
    assert captured[0]["auxiliary_output_controls"] == {"hidden_states": "audio_enabled"}
    export = captured[0]["prefill_input_export"]
    assert export["enabled_control"] == "audio_enabled"
    assert export["context_field"] == "thinker_prompt_context"
    assert export["content"]["output"] == "accept-hidden/layer=17/bf16/mrope-v1"
    LlmBackend._validate_native_generate_contract(role)
    assert "_generate_with_inputs" not in vars(Qwen3OmniThinkerRole)
    assert "_augment_generation_frame" not in vars(Qwen3OmniThinkerRole)
    assert "_build_join_aux_inputs" not in vars(Qwen3OmniThinkerRole)
    import omni_qwen3_omni_input_native
    expected_resources = object()
    role.memory_manager = SimpleNamespace(_resources=SimpleNamespace(export_output_service=lambda: expected_resources))
    role._talker_bridge_chunk_tokens = 8
    role._talker_bridge_streaming_enabled = True
    def bind(chunk, streaming, resources):
        assert (chunk, streaming) == (8, True)
        assert resources is expected_resources
        return "native-capsule"
    monkeypatch.setattr(omni_qwen3_omni_input_native, "thinker_service", bind)
    assert role._native_business_hook() == "native-capsule"


def test_native_thinker_user_header_does_not_load_a_backend_tokenizer():
    role = object.__new__(Qwen3OmniThinkerRole)
    role.model_config = {"im_start_token_id": 151644, "user_token_id": 872}
    role._get_tokenizer = lambda: pytest.fail("backend must not tokenize the user header")
    assert role._native_user_header() == [151644, 872]
    for invalid in (None, True, -1, "872"):
        role.model_config["user_token_id"] = invalid
        with pytest.raises(ValueError, match="user_token_id"):
            role._native_user_header()


def test_native_talker_startup_binds_business_and_metadata_contract(monkeypatch):
    import omni_qwen3_omni_input_native
    role = object.__new__(Qwen3OmniTalkerRole)
    role.config = {}
    role.root_config = SimpleNamespace(im_start_token_id=100, im_end_token_id=101,
        user_token_id=2, system_token_id=3, assistant_token_id=4,
        tts_pad_token_id=20, tts_bos_token_id=21)
    role.thinker_config = SimpleNamespace(audio_token_id=10, image_token_id=11, video_token_id=12)
    role.talker_config = SimpleNamespace(codec_nothink_id=30, codec_think_bos_id=31,
        codec_think_eos_id=32, codec_pad_id=33, codec_bos_id=34, codec_eos_token_id=35,
        speaker_id={"Ethan": 40}, text_config=SimpleNamespace(hidden_size=3))
    role._thinker_hidden_size = 2
    role.audio_code_width = 16
    role._incremental_text_start_tokens = 8
    role._incremental_text_enabled = True
    role.codec_chunk_frames = 25
    role.initial_codec_chunk_frames = 5
    resource = object()
    inputs = object()
    role.memory_manager = SimpleNamespace(_resources=SimpleNamespace(
        export_output_service=lambda: resource, export_input_service=lambda: inputs))
    def bind(config, resources, input_service):
        config = json.loads(config)
        assert resources is resource
        assert input_service is inputs
        assert config["tokens"]["modalities"] == [10, 11, 12]
        assert config["tokens"]["codec_eos"] == 35
        assert config["speakers"] == {"ethan": 40}
        assert (config["thinker_width"], config["talker_width"], config["code_width"]) == (2, 3, 16)
        assert (config["minimum_text"], config["chunk"], config["initial_chunk"]) == (8, 25, 5)
        return "business-capsule"
    monkeypatch.setattr(omni_qwen3_omni_input_native, "talker_service", bind)
    assert role._native_business_hook() == "business-capsule"
    assert role._native_prompt_hook() is None
    LlmBackend._validate_native_generate_contract(role)
    assert "_generate_with_inputs" not in vars(Qwen3OmniTalkerRole)
    assert "cancel_generate" not in vars(Qwen3OmniTalkerRole)


def test_thinker_declares_checkpoint_eos_before_sglang_metadata():
    role = object.__new__(Qwen3OmniThinkerRole)
    role.model_config = {"im_end_token_id": 151645}
    for explicit in (None, 7, [7, 9]):
        overrides = {"architectures": ["model"]}
        if explicit is not None:
            overrides["eos_token_id"] = explicit
        role.server_args = SimpleNamespace(json_model_override_args=json.dumps(overrides))
        role._configure_server_args_before_model_metadata()
        actual = json.loads(role.server_args.json_model_override_args)
        assert actual["eos_token_id"] == (151645 if explicit is None else explicit)
        assert actual["architectures"] == ["model"]


def test_thinker_talker_business_uses_native_generate_contract():
    from omni_flow.examples.qwen3_omni.role_impl.thinker import Qwen3OmniThinkerRole
    role = object.__new__(Qwen3OmniThinkerRole)
    role.config = {"session_hold": True}
    role._validate_native_generate_contract()
    assert "_native_business_hook" in vars(Qwen3OmniThinkerRole)
