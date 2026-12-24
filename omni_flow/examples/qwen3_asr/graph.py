"""Split-tower ASR with optional, independent Qwen3 forced alignment."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance

kv_cache = GlobalParameters(equivalent="kv_cache")
llm = Role(launch_order=0, needs_kv_pool_barrier=True)
audio_encoder = Role(launch_order=0, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)
input_request = Placeholder()

(
    request_step,
    pad_token_id,
    hash_id,
    audio,
    modality_offset,
    modality_source_length,
    full_text_ids,
    modality_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
    return_timestamps,
    alignment_language,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "qwen3_asr.parse_request",
            "class": (
                "omni_flow.examples.qwen3_asr.role_impl."
                "sglang_backend_request.Qwen3ASRRequestParser"
            ),
            "source_role": "llm",
        },
    },
)

audio_emb, alignment_audio = audio_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs=[audio, hash_id],
    batching_strategy=BatchingStrategy.DynamicBatching,
)


(
    output_text,
    output_tokens,
    step,
    full_output_text,
    joined_alignment_audio,
    joined_alignment_language,
    joined_return_timestamps,
) = llm.generate(
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            audio_emb,
            alignment_audio,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            modality_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
            return_timestamps,
            alignment_language,
        ],
    ],
    activate_by_count={"audio_emb": modality_count, "full_text_ids": 1},
    passthrough_keys={
        "sampling_params": {},
        "input_extra_infos": {},
        "alignment_audio": {},
        "return_timestamps": {},
        "alignment_language": {},
    },
    config={
        "assemble_input": True,
        "terminal_output_fields": {
            "alignment_audio": "joined_alignment_audio",
            "alignment_language": "joined_alignment_language",
            "return_timestamps": "joined_return_timestamps",
        },
    },
)

timestamps = audio_encoder.align(
    inputs=[
        joined_alignment_audio,
        joined_return_timestamps,
        joined_alignment_language,
        full_output_text,
    ],
    input_name_map={
        "joined_alignment_audio": "alignment_audio",
        "joined_return_timestamps": "return_timestamps",
        "joined_alignment_language": "alignment_language",
    },
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
    finish_flags=[timestamps],
)
