"""Request adapters separate native memory awaits from tensor producer work."""

import asyncio
import importlib
import threading
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("module_name,class_name", [
    ("llm", "OpenVLALlmBackend"), ("llm_oft", "OpenVLAOFTLlmBackend"),
])
def test_derived_multimodal_mask_is_not_a_history_input(module_name, class_name):
    module = importlib.import_module("omni_flow.examples.openvla.role_impl." + module_name)
    backend = getattr(module, class_name).__new__(getattr(module, class_name))
    config = {}
    backend._configure_request_cache_config(config, model_hidden_size=8, model_dtype="bfloat16")
    assert "input_embs" in config["request_cache_input_names"]
    assert "multimodal_fill_mask" not in config["request_cache_input_names"]


def test_action_token_adapter_declares_native_result_service(monkeypatch):
    import json
    import omni_flow_data_flow_v2_native as native
    from omni_flow.examples.openvla.role_impl.llm import OpenVLALlmBackend
    captured = []
    output_service = object()
    class Admission:
        @staticmethod
        def token_result_service(config, service):
            captured.append((json.loads(config), service))
            return 'native-result-service'
    monkeypatch.setattr(native, 'NativeGenerateAdmission', Admission)
    role = object.__new__(OpenVLALlmBackend)
    role.memory_manager = SimpleNamespace(_resources=SimpleNamespace(export_output_service=lambda: output_service))
    assert role._native_business_hook() == 'native-result-service'
    assert captured[0][0]['output'] == 'token_ids'
    assert captured[0][0]['metadata_output'] == 'generation_metadata'
    assert captured[0][0]['count_metadata'] == 'autoregressive_tokens'
    assert captured[0][1] is output_service
    assert '_generate_with_inputs' not in vars(OpenVLALlmBackend)



# OFT/SmolVLA numerical prompt assertions run on their native apply() paths.
