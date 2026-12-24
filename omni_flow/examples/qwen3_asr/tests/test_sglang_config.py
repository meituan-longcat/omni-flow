from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from sglang.srt.models.registry import ModelRegistry
from transformers import AutoConfig

from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.llm_backend import (
    register_request_cache_param,
)
from omni_flow.compute_flow.llm.backends.sglang.initialization import runtime_model_metadata
from omni_flow.compute_flow.llm.backends.sglang.initialization import (
    build_server_args_from_backend_params,
)
from omni_flow.examples.qwen3_asr.role_impl import sglang_backend as _backend
from omni_flow.examples.qwen3_asr.role_impl.modeling.configuration_qwen3_asr import (
    Qwen3ASRConfig,
)


def test_backend_import_registers_qwen3_asr_config_before_actor_init():
    assert _backend._configuration_qwen3_asr.Qwen3ASRConfig is Qwen3ASRConfig
    assert isinstance(AutoConfig.for_model("qwen3_asr"), Qwen3ASRConfig)
    assert "Qwen3ASRSplitForConditionalGeneration" in ModelRegistry.models


def test_qwen_backend_joins_embeddings_on_actor_device(monkeypatch):
    expected = torch.device("cuda", 3)
    monkeypatch.setattr(SglangBackend, "__init__", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_backend, "resolve_actor_device", lambda: expected)

    backend = _backend.Qwen3ASRSglangBackend()

    assert backend.compute_device == expected


@pytest.mark.parametrize("hidden_size", [1024, 2048])
def test_nested_text_model_metadata_drives_request_cache_width(hidden_size, monkeypatch):
    runtime = SimpleNamespace(
        hidden_size=hidden_size,
        dtype=torch.bfloat16,
        context_len=32768,
    )
    server_args = SimpleNamespace()
    monkeypatch.setattr("omni_flow.compute_flow.llm.backends.sglang.initialization.model_config_from_args",
                        lambda args: runtime)
    raw_config = {
        "model_type": "qwen3_asr",
        "thinker_config": {"text_config": {"hidden_size": hidden_size}},
    }

    resolved, actual_hidden_size, dtype = runtime_model_metadata(
        server_args, raw_config
    )
    request_cache_config = {
        "request_cache_name_dtype_dim": [
            "input_embs,float16,7",
            "other,int32,1",
            ("input_embs", "float32", 9),
        ]
    }
    register_request_cache_param(
        request_cache_config,
        "input_embs",
        dtype,
        actual_hidden_size,
    )

    assert resolved is runtime
    assert raw_config["hidden_size"] == hidden_size
    assert raw_config["dtype"] == "bfloat16"
    assert raw_config["max_position_embeddings"] == 32768
    assert request_cache_config["request_cache_name_dtype_dim"] == [
        "other,int32,1",
        f"input_embs,bfloat16,{hidden_size}",
    ]


def test_only_qwen_config_uses_internal_hidden_size_placeholder():
    example_dir = Path(__file__).parents[1]
    config_source = (example_dir / "config.yaml").read_text(encoding="utf-8")
    assert (
        '"input_embs,bfloat16,${OMNI_FLOW_MODEL_HIDDEN_SIZE}"' in config_source
    )
    for relative_path in ("resource.yaml", "start.sh"):
        source = (example_dir / relative_path).read_text(encoding="utf-8")
        assert "OMNI_FLOW_MODEL_HIDDEN_SIZE" not in source


@pytest.mark.parametrize("hidden_size", [1024, 2048])
@pytest.mark.parametrize("configured_dim", ["${OMNI_FLOW_MODEL_HIDDEN_SIZE}", "999"])
def test_qwen_backend_resolves_its_request_cache_width(hidden_size, configured_dim):
    backend = object.__new__(_backend.Qwen3ASRSglangBackend)
    request_cache_config = {
        "request_cache_name_dtype_dim": [
            f"input_embs,bfloat16,{configured_dim}",
            "other,int32,1",
        ]
    }

    backend._configure_request_cache_config(
        request_cache_config,
        model_hidden_size=hidden_size,
        model_dtype="bfloat16",
    )

    assert request_cache_config["request_cache_name_dtype_dim"] == [
        f"input_embs,bfloat16,{hidden_size}",
        "other,int32,1",
    ]


def test_qwen_config_provides_real_model_ids_for_external_hash_cache():
    config_source = (Path(__file__).parents[1] / "config.yaml").read_text(
        encoding="utf-8"
    )
    graph_source = (Path(__file__).parents[1] / "graph.py").read_text(
        encoding="utf-8"
    )

    assert "use_sglang_hash_ids" not in config_source
    assert '"sequence_input_ids,int32,1"' in config_source
    assert (
        'request_cache_input_names: ["sequence_input_ids", "input_embs"]'
        in config_source
    )
    assert (
        'kv_cache = GlobalParameters(equivalent="kv_cache")'
        in graph_source
    )
    assert "global_parameters=[kv_cache]" in graph_source


def test_sglang_init_always_disables_multimodal_processing(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    server_args = SimpleNamespace(
        model_path=str(tmp_path),
        enable_multimodal=None,
    )

    with mock.patch(
        "omni_flow.compute_flow.llm.backends.sglang.initialization.prepare_server_args",
        return_value=server_args,
    ), mock.patch("omni_flow.compute_flow.llm.backends.sglang.initialization.model_config_from_args",
                  return_value=SimpleNamespace(hf_config=SimpleNamespace())):
        actual, _ = build_server_args_from_backend_params(
            {"model_path": str(tmp_path)}
        )

    assert actual.enable_multimodal is False
    assert not hasattr(actual, "model_config")
    assert actual.language_model_only is False
    assert actual.language_only is False


def test_sglang_init_reads_decrypted_config_file_relative_to_model(tmp_path):
    (tmp_path / "llm_config.json").write_text(
        '{"hidden_size": 2048, "model_type": "qwen2_5_vl"}',
        encoding="utf-8",
    )
    server_args = SimpleNamespace(
        model_path=str(tmp_path),
        decrypted_config_file="llm_config.json",
        enable_multimodal=None,
    )

    with mock.patch(
        "omni_flow.compute_flow.llm.backends.sglang.initialization.prepare_server_args",
        return_value=server_args,
    ), mock.patch("omni_flow.compute_flow.llm.backends.sglang.initialization.model_config_from_args",
                  return_value=SimpleNamespace(hf_config=SimpleNamespace())):
        actual, model_config = build_server_args_from_backend_params(
            {
                "model_path": str(tmp_path),
                "decrypted_config_file": "llm_config.json",
            }
        )

    assert actual.enable_multimodal is False
    assert model_config == {"hidden_size": 2048, "model_type": "qwen2_5_vl"}
