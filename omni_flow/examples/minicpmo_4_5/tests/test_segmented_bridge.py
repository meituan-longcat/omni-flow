from __future__ import annotations


import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from omni_flow.examples.minicpmo_4_5.role_impl.layout import (
    MINICPM_TALKER_INPUT_BOUNDARY,
    MINICPM_TALKER_INPUT_MODE_KEY,
    MINICPM_TALKER_INPUT_SEMANTIC,
    MINICPM_TALKER_TEXT_TOKEN_IDS_KEY,
    MINICPM_TALKER_THINKER_HIDDEN_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.modeling.talker import (
    MiniCPMO45SglangTalker,
)
from omni_flow.examples.minicpmo_4_5.role_impl.talker import (
    MiniCPMO45TalkerRole,
)
from omni_flow.examples.minicpmo_4_5.role_impl.thinker import (
    MiniCPMO45ThinkerRole,
)


def test_thinker_binds_native_bridge_without_python_generate(monkeypatch):
    # Alignment/stream-end cases moved to native/lib.rs; real MM dense output
    # and cleanup are covered by test_native_minicpm_bridge_preserves_dense_hidden_tensor.
    import sys
    captured = []
    resource_service, bridge_service = object(), object()
    def native_factory(chunk, streaming, resources):
        captured.append((chunk, streaming, resources))
        return bridge_service
    monkeypatch.setitem(sys.modules, "omni_minicpmo_bridge_native",
                        SimpleNamespace(thinker_service=native_factory))
    role = object.__new__(MiniCPMO45ThinkerRole)
    role.config = {}
    role._talker_bridge_streaming_enabled = True
    role._talker_bridge_chunk_tokens = 2
    role.memory_manager = SimpleNamespace(_resources=SimpleNamespace(
        export_output_service=lambda: resource_service))
    role._validate_native_generate_contract()
    assert role._native_business_hook() is bridge_service
    assert captured == [(2, True, resource_service)]
    assert not hasattr(role, "_generate_with_inputs")

def test_talker_projection_runs_in_forward_and_preserves_feedback_rows():
    model = object.__new__(MiniCPMO45SglangTalker)
    object.__setattr__(
        model,
        "tts_config",
        SimpleNamespace(
            llm_dim=2, hidden_size=2, normalize_projected_hidden=False
        ),
    )
    embedding = torch.nn.Embedding(16, 2)
    projector = torch.nn.Identity()
    object.__setattr__(model, "emb_text", embedding)
    object.__setattr__(model, "projector_semantic", projector)
    base = torch.tensor([[20.0, 21.0], [0.0, 0.0], [0.0, 0.0]])
    forward_batch = SimpleNamespace(
        request_cache_input={
            SEQUENCE_INPUT_EMBS_KEY: base,
            MINICPM_TALKER_TEXT_TOKEN_IDS_KEY: torch.tensor([[0], [1], [8]]),
            MINICPM_TALKER_THINKER_HIDDEN_KEY: torch.tensor(
                [[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]
            ),
            MINICPM_TALKER_INPUT_MODE_KEY: torch.tensor(
                [
                    [0],
                    [MINICPM_TALKER_INPUT_SEMANTIC],
                    [MINICPM_TALKER_INPUT_BOUNDARY],
                ]
            ),
        }
    )
    output = model._history_input_embeddings(
        torch.tensor([0, 0, 0]), forward_batch, None
    )

    torch.testing.assert_close(output[0], base[0])
    torch.testing.assert_close(
        output[1], embedding(torch.tensor(1)) + torch.tensor([3.0, 4.0])
    )
    torch.testing.assert_close(output[2], embedding(torch.tensor(8)))


def test_talker_binds_native_bridge_without_inheriting_python_generate(monkeypatch):
    import sys
    captured = []
    resources, bridge = object(), object()
    def native_factory(config, service):
        captured.append((json.loads(config), service))
        return bridge
    monkeypatch.setitem(sys.modules, "omni_minicpmo_bridge_native", SimpleNamespace(talker_service=native_factory))
    role = object.__new__(MiniCPMO45TalkerRole)
    role.config = {}
    role._streaming_segment_max_new_tokens = 500
    role.codec_chunk_frames = 25
    role.initial_codec_chunk_frames = 0
    role.server_args = SimpleNamespace(stream_interval=8)
    role._runtime_model_config = SimpleNamespace(hf_config=SimpleNamespace(tts_config=SimpleNamespace(
        llm_dim=4096, hidden_size=768, num_text_tokens=100, text_eos_token_id=90,
        audio_bos_token_id=91, max_position_embeddings=4096)))
    role.memory_manager = SimpleNamespace(_resources=SimpleNamespace(export_output_service=lambda: resources))
    role._validate_native_generate_contract()
    assert role._native_business_hook() is bridge
    assert captured[0][0]["thinker_width"] == 4096
    assert captured[0][0]["segment_budget"] == 500
    assert captured[0][1] is resources
    assert not hasattr(role, "_generate_with_inputs")
    assert not hasattr(role, "cancel_generate")
