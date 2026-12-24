"""Pure data builders shared by TTS RequestCache contract tests."""


def complete_tts_request_cache_config(
    *,
    hidden_size: int,
    audio_code_width: int,
    model_dtype: str = "bfloat16",
    prefill_cuda_graph: bool = False,
) -> dict:
    """Return the complete self-contained schema required by every TTS role."""

    config = {
        "request_cache_name_dtype_dim": [
            "sequence_input_ids,int32,1",
            "sequence_hash_ids,int32,1",
            f"input_embs,{model_dtype},{hidden_size}",
            f"audio_codes,int64,{audio_code_width}",
        ],
        "request_cache_input_names": [
            "sequence_input_ids",
            "input_embs",
        ],
        "request_cache_output_names": [
            "sequence_input_ids",
            "sequence_hash_ids",
            "input_embs",
            "audio_codes",
        ],
        "request_cache_server_output_names": ["audio_codes"],
    }
    if prefill_cuda_graph:
        config["prefill_cuda_graph"] = True
    return config
