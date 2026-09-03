"""Fish Speech S2-Pro: join input -> native SGLang AR -> audio decoder."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)

kv_cache = GlobalParameters(equivalent="kv_cache", recomputable=True)
talker = Role(launch_order=0)
audio_decoder = Role(launch_order=1)
entry = Role(launch_order=2)
tts_request = Placeholder()

(
    request_step,
    parsed_request,
    request_hash,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = talker.parse_request(
    inputs_or=[[tts_request]],
    config={"join_mode": True},
    load_balance=SessionLoadBalance(),
)

(
    full_text_ids,
    modality_emb,
    modality_offset,
    modality_source_length,
    pad_token_id,
    hash_id,
    modality_count,
) = talker.prepare_conditioning(
    inputs=[parsed_request, request_hash],
    input_name_map={"parsed_request": "tts_request"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    joined_modality_mask,
    prefill_len,
    only_prefill,
    need_decode,
    joined_max_new_tokens,
    joined_sampling_params,
    joined_input_extra_infos,
) = talker.join_input(
    inputs_or=[
        [
            modality_emb,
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
        ],
    ],
    activate_by_count={
        "modality_emb": modality_count,
        "full_text_ids": 1,
    },
    passthrough_keys={
        "sampling_params": {},
        "input_extra_infos": {},
    },
    output_name_map={
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "input_extra_infos": "joined_input_extra_infos",
    },
    load_balance=SessionLoadBalance(),
)

(
    audio_codes,
    sequence_no,
    is_final,
    frame_count,
    generation_id,
    decoder_context,
) = talker.generate(
    inputs_or=[
        [
            prefill_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb,
            joined_max_new_tokens,
            joined_sampling_params,
            joined_input_extra_infos,
        ],
        [
            prefill_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb,
            only_prefill,
            joined_input_extra_infos,
        ],
    ],
    input_name_map={
        "joined_max_new_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
        "joined_input_extra_infos": "input_extra_infos",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

(
    audio_parts,
    sample_rate,
    decoded_sequence_no,
    decoder_finish,
    decoder_metadata,
) = audio_decoder.decode(
    inputs=[
        audio_codes,
        sequence_no,
        is_final,
        frame_count,
        generation_id,
        decoder_context,
    ],
    output_name_map={"sequence_no": "decoded_sequence_no"},
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="speech",
    inputs=[tts_request],
    wait_outputs=[
        audio_parts,
        sample_rate,
        decoded_sequence_no,
        decoder_finish,
        decoder_metadata,
    ],
)
