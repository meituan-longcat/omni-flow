"""Startup schema remains shared; codec business tests live in native/lib.rs."""
from omni_flow.compute_flow.llm.tts.test_support import complete_tts_request_cache_config
from omni_flow.examples.minicpmo_4_5.role_impl.talker import MiniCPMO45TalkerRole


def test_minicpm_talker_inherits_complete_tts_request_cache_contract():
    role = object.__new__(MiniCPMO45TalkerRole)
    role.sequence_input_ids_key = "sequence_input_ids"
    role.sequence_hash_ids_key = "sequence_hash_ids"
    role.input_embs_key = "input_embs"
    config = complete_tts_request_cache_config(
        hidden_size=768, audio_code_width=1
    )

    role._configure_request_cache_config(
        config,
        model_hidden_size=768,
        model_dtype="bfloat16",
    )

    assert "sequence_input_ids,int32,1" in config["request_cache_name_dtype_dim"]
    assert "sequence_hash_ids,int32,1" in config[
        "request_cache_name_dtype_dim"
    ]
    assert "input_embs,bfloat16,768" in config[
        "request_cache_name_dtype_dim"
    ]
    assert "audio_codes,int64,1" in config["request_cache_name_dtype_dim"]
    assert config["request_cache_input_names"] == [
        "sequence_input_ids",
        "input_embs",
    ]
    from omni_flow.data_flow.client.protocol.sequence_schema import next_decode_input_names
    assert "input_embs" in next_decode_input_names(config)
    assert "sequence_hash_ids" in config["request_cache_output_names"]
    assert "audio_codes" in config["request_cache_server_output_names"]
