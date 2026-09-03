"""Pure data builders shared by TTS RequestCache contract tests."""


def complete_tts_request_cache_config(
    *, hidden_size: int, audio_code_width: int, model_dtype: str = "bfloat16"
) -> dict:
    """Return the complete self-contained schema required by every TTS role."""

    return {
        "request_cache_name_dtype_dim": [
            "history_input_ids,int32,1",
            "history_input_hash_ids,int32,1",
            f"history_input_embs,{model_dtype},{hidden_size}",
            f"audio_codes,int64,{audio_code_width}",
        ],
        "request_cache_input_names": [
            "history_input_ids",
            "history_input_embs",
        ],
        "request_cache_output_names": [
            "history_input_ids",
            "history_input_hash_ids",
            "history_input_embs",
            "audio_codes",
        ],
        "request_cache_server_output_names": ["audio_codes"],
        "request_cache_feedback_names": ["history_input_embs"],
    }
