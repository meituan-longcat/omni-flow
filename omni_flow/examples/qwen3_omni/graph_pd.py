"""Qwen3-Omni Thinker PD (symmetric PeerSession) -> single-instance Talker (session_hold) -> streaming Code2Wav."""

from omni_flow.control_flow.sdk.graph import (
    BatchingStrategy,
    GlobalParameters,
    KeyedLoadBalance,
    Placeholder,
    Role,
    SessionLoadBalance,
)

thinker_kv_cache = GlobalParameters(equivalent="kv_cache")
talker_kv_cache = GlobalParameters(equivalent="kv_cache")

vision_encoder = Role(launch_order=0)
audio_encoder = Role(launch_order=0)
audio_decoder = Role(launch_order=0)
thinker_prefill = Role(launch_order=1, needs_kv_pool_barrier=True)
thinker = Role(launch_order=1, needs_kv_pool_barrier=True)
talker = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=3)

input_request = Placeholder()

(
    request_step,
    pad_token_id,
    hash_id,
    image,
    video,
    audio,
    modality_offset,
    modality_source_length,
    full_text_ids,
    modality_count,
    image_count,
    video_count,
    audio_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "default_output_modalities": ["text", "audio"],
        "request_parser": {
            "implementation": "qwen3_omni.parse_request",
            "class": (
                "omni_flow.examples.qwen3_omni.role_impl."
                "thinker_request.Qwen3OmniThinkerRequestParser"
            ),
            "source_role": "thinker_prefill",
        },
    },
    load_balance=SessionLoadBalance(),
)

(
    visual_emb,
    input_deepstack_embeds,
    image_grid_thw,
    video_grid_thw,
    second_per_grid_ts,
) = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[image, hash_id], [video, hash_id]],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

audio_emb, audio_feature_lengths = audio_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs=[audio, hash_id],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

(
    prefill_output_text,
    prefill_output_tokens,
    prefill_step,
    decode_prefill_len,
    decode_kv_prefix_len,
    prefill_remaining_tokens,
    peer_sync_epoch,
    joined_sampling_params,
    joined_input_extra_infos,
    prefill_talker_prompt_ids,
    prefill_talker_prompt_hidden_states,
    prefill_talker_prompt_mrope_positions,
    prefill_talker_prompt_content,
    prefill_talker_prompt_start_len,
    prefill_talker_history,
    prefill_talker_input_ids,
    prefill_bridge_sequence_no,
    prefill_bridge_is_final,
    prefill_bridge_generation_id,
    prefill_talker_max_new_tokens,
    prefill_talker_sampling_params,
    prefill_talker_input_extra_infos,
) = thinker_prefill.generate(
    global_parameters=[thinker_kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            visual_emb,
            input_deepstack_embeds,
            video_grid_thw,
            second_per_grid_ts,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            visual_emb,
            input_deepstack_embeds,
            image_grid_thw,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            audio_emb,
            audio_feature_lengths,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            modality_count,
            image_count,
            video_count,
            audio_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    activate_by_count={
        "image_grid_thw": image_count,
        "video_grid_thw": video_count,
        "audio_emb": audio_count,
        "full_text_ids": 1,
    },
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    output_name_map={
        "output_text": "prefill_output_text",
        "output_tokens": "prefill_output_tokens",
        "step": "prefill_step",
        "prefill_len": "decode_prefill_len",
        "kv_prefix_len": "decode_kv_prefix_len",
        "max_new_tokens": "prefill_remaining_tokens",
        "talker_prompt_ids": "prefill_talker_prompt_ids",
        "talker_prompt_hidden_states": "prefill_talker_prompt_hidden_states",
        "talker_prompt_mrope_positions": "prefill_talker_prompt_mrope_positions",
        "talker_prompt_content": "prefill_talker_prompt_content",
        "talker_prompt_start_len": "prefill_talker_prompt_start_len",
        "talker_history": "prefill_talker_history",
        "talker_input_ids": "prefill_talker_input_ids",
        "bridge_sequence_no": "prefill_bridge_sequence_no",
        "bridge_is_final": "prefill_bridge_is_final",
        "bridge_generation_id": "prefill_bridge_generation_id",
        "talker_max_new_tokens": "prefill_talker_max_new_tokens",
        "talker_sampling_params": "prefill_talker_sampling_params",
        "talker_input_extra_infos": "prefill_talker_input_extra_infos",
    },
    config={
        "as_llm_prefill": True,
        "assemble_input": True,
        "count_scope": "activation",
        "terminal_output_fields": {
            "sampling_params": "joined_sampling_params",
            "input_extra_infos": "joined_input_extra_infos",
        },
    },
)

(
    output_text,
    output_tokens,
    step,
    talker_prompt_ids,
    talker_prompt_hidden_states,
    talker_prompt_mrope_positions,
    talker_prompt_content,
    talker_prompt_start_len,
    talker_history,
    talker_input_ids,
    bridge_sequence_no,
    bridge_is_final,
    bridge_generation_id,
    talker_max_new_tokens,
    talker_sampling_params,
    talker_input_extra_infos,
) = thinker.generate(
    global_parameters=[thinker_kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            decode_prefill_len,
            decode_kv_prefix_len,
            prefill_remaining_tokens,
            peer_sync_epoch,
            joined_sampling_params,
            joined_input_extra_infos,
        ],
    ],
    input_name_map={
        "decode_prefill_len": "prefill_len",
        "decode_kv_prefix_len": "kv_prefix_len",
        "prefill_remaining_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
        "joined_input_extra_infos": "input_extra_infos",
    },
    config={"count_scope": "activation"},
)

(
    audio_codes,
    sequence_no,
    is_final,
    frame_count,
    generation_id,
    decoder_context,
    codec_decoder_metadata,
) = talker.generate(
    output_name_map={"decoder_metadata": "codec_decoder_metadata"},
    global_parameters=[talker_kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            prefill_talker_prompt_ids,
            prefill_talker_prompt_hidden_states,
            prefill_talker_prompt_mrope_positions,
            prefill_talker_prompt_content,
            prefill_talker_prompt_start_len,
            prefill_talker_history,
            prefill_talker_input_ids,
            prefill_bridge_sequence_no,
            prefill_bridge_is_final,
            prefill_bridge_generation_id,
            prefill_talker_max_new_tokens,
            prefill_talker_sampling_params,
            prefill_talker_input_extra_infos,
        ],
        [
            talker_prompt_ids,
            talker_prompt_hidden_states,
            talker_prompt_mrope_positions,
            talker_prompt_content,
            talker_prompt_start_len,
            talker_history,
            talker_input_ids,
            bridge_sequence_no,
            bridge_is_final,
            bridge_generation_id,
            talker_max_new_tokens,
            talker_sampling_params,
            talker_input_extra_infos,
        ],
    ],
    input_name_map={
        "prefill_talker_prompt_ids": "talker_prompt_ids",
        "prefill_talker_prompt_hidden_states": "talker_prompt_hidden_states",
        "prefill_talker_prompt_mrope_positions": "talker_prompt_mrope_positions",
        "prefill_talker_prompt_content": "talker_prompt_content",
        "prefill_talker_prompt_start_len": "talker_prompt_start_len",
        "prefill_talker_history": "talker_history",
        "prefill_talker_input_ids": "talker_input_ids",
        "prefill_bridge_sequence_no": "bridge_sequence_no",
        "prefill_bridge_is_final": "bridge_is_final",
        "prefill_bridge_generation_id": "bridge_generation_id",
        "prefill_talker_max_new_tokens": "talker_max_new_tokens",
        "prefill_talker_sampling_params": "talker_sampling_params",
        "prefill_talker_input_extra_infos": "talker_input_extra_infos",
    },
    config={"assemble_input": True},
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
        codec_decoder_metadata,
    ],
    input_name_map={"codec_decoder_metadata": "decoder_metadata"},
    output_name_map={"sequence_no": "decoded_sequence_no"},
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="chat",
    inputs=[input_request],
    wait_outputs_or=[
        [output_text, output_tokens, step],
        [prefill_output_text, prefill_output_tokens, prefill_step],
        [
            audio_parts,
            sample_rate,
            decoded_sequence_no,
            decoder_finish,
            decoder_metadata,
        ],
    ],
    wait_output_name_map={
        "prefill_output_text": "output_text",
        "prefill_output_tokens": "output_tokens",
        "prefill_step": "step",
    },
)
