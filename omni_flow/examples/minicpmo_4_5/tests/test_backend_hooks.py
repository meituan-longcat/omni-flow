from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)
from omni_flow.examples.minicpmo_4_5.role_impl.talker import MiniCPMO45TalkerRole


class _Memory:
    @staticmethod
    def create_output(name, **kwargs):
        del name
        return torch.empty(kwargs["shape"], dtype=kwargs["dtype"])

    @staticmethod
    def wrap_output_for_return(value):
        return value


def _role() -> MiniCPMO45TalkerRole:
    role = object.__new__(MiniCPMO45TalkerRole)
    role.memory_manager = _Memory()
    role.codec_chunk_frames = 25
    return role


def test_tts_backend_hooks_preserve_minicpm_decoder_context():
    role = _role()
    values = {
        "input_extra_infos": json.dumps(
            {
                "generation_id": "speech-7",
                "reference_audio": "/tmp/reference.wav",
                "codec_chunk_frames": 12,
                "thinker_step": 101,
            }
        ),
        "prefill_len": 40,
    }
    meta = SimpleNamespace(gc_id="request-1", session_id="session-1", meta={})
    frame = role._codec_frame(
        torch.tensor([[1], [2]]),
        meta,
        sequence_no=3,
        is_final=True,
        input_values=values,
    )
    assert role._request_codec_chunk_frames(values) == 12
    assert frame["generation_id"] == "speech-7"
    assert frame["sequence_no"] == 3
    assert frame["frame_count"] == 2
    assert json.loads(frame["decoder_metadata"]) == {
        "generation_id": "speech-7",
        "thinker_step": 101,
        "talker_step": 42,
    }
    assert json.loads(frame["decoder_context"]) == {
        "reference_audio": "/tmp/reference.wav"
    }


def test_talker_checkpoint_uses_cumulative_codec_frames():
    role = _role()
    values = {
        "input_extra_infos": json.dumps(
            {"generation_id": "g", "thinker_step": 17}
        ),
        "prefill_len": 9,
    }
    metadata = role.codec_frame_metadata(
        values,
        SimpleNamespace(),
        sequence_no=2,
        is_final=False,
        frame_count=4,
        generated_frame_count=29,
    )
    assert metadata == {
        "generation_id": "g",
        "thinker_step": 17,
        "talker_step": 38,
    }


def test_minicpm_chunk_hook_rejects_non_positive_override():
    role = _role()
    with pytest.raises(ValueError, match="codec_chunk_frames"):
        role._request_codec_chunk_frames(
            {"input_extra_infos": '{"codec_chunk_frames": 0}'}
        )


def test_minicpm_talker_inherits_complete_tts_request_cache_contract():
    role = _role()
    role.history_input_ids_key = "history_input_ids"
    role.history_input_hash_ids_key = "history_input_hash_ids"
    role.history_input_embs_key = "history_input_embs"
    config = complete_tts_request_cache_config(
        hidden_size=768, audio_code_width=1
    )

    role._configure_request_cache_config(
        config,
        model_hidden_size=768,
        model_dtype="bfloat16",
    )

    assert "history_input_ids,int32,1" in config["request_cache_name_dtype_dim"]
    assert "history_input_hash_ids,int32,1" in config[
        "request_cache_name_dtype_dim"
    ]
    assert "history_input_embs,bfloat16,768" in config[
        "request_cache_name_dtype_dim"
    ]
    assert "audio_codes,int64,1" in config["request_cache_name_dtype_dim"]
    assert config["request_cache_input_names"] == [
        "history_input_ids",
        "history_input_embs",
    ]
    assert config["request_cache_feedback_names"] == ["history_input_embs"]
    assert "history_input_hash_ids" in config["request_cache_output_names"]
    assert "audio_codes" in config["request_cache_server_output_names"]
