"""MiniCPM-o 4.5 split-tower multimodal understanding and speech graph.

The visual and audio towers are independent, dynamically batched Roles.  The
Thinker owns persistent input history and KV pages.  Its generated text hidden
states form an explicit handoff to the Talker, whose codec chunks are decoded
by request-owned Token2Wav state.
"""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)


# Thinker and Talker have independent cache ownership and incompatible tensor
# layouts. Distinct graph declarations make that boundary explicit. Compute
# operators still use the canonical history_info/kv_cache protocol internally;
# the graph schema maps each capability to the corresponding physical name.
thinker_history_info = GlobalParameters(equivalent="history_info")
thinker_kv_cache = GlobalParameters(
    equivalent="kv_cache", recomputable=True,
)
talker_history_info = GlobalParameters(equivalent="history_info")
talker_kv_cache = GlobalParameters(
    equivalent="kv_cache", recomputable=True,
)

vision_encoder = Role(launch_order=0)
audio_encoder = Role(launch_order=0)
audio_decoder = Role(launch_order=0)
thinker = Role(launch_order=1, needs_kv_pool_barrier=True)
# Thinker and Talker own independent paged-KV pools.  Initialize them in
# separate batches, matching the Qwen3-Omni lifecycle and avoiding concurrent
# global-pool negotiation between two autoregressive engines.
talker = Role(launch_order=2)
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
    visual_count,
    audio_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = thinker.parse_request(
    inputs_or=[[input_request]],
    config={"join_mode": True},
    load_balance=SessionLoadBalance(),
)

image_emb = vision_encoder.encode(
    inputs_or=[[image], [video]],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

audio_emb = audio_encoder.encode(
    inputs=[audio],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    joined_modality_mask,
    prefill_len,
    kv_prefix_len,
    only_prefill,
    need_decode,
    joined_max_new_tokens,
    joined_sampling_params,
    joined_input_extra_infos,
) = thinker.join_input(
    inputs_or=[
        [
            image_emb,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            audio_emb,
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
            visual_count,
            audio_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    activate_by_count={
        "image_emb": visual_count,
        "audio_emb": audio_count,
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
    global_parameters=[thinker_history_info],
    load_balance=SessionLoadBalance(),
)

(
    output_text,
    output_tokens,
    step,
    tts_token_ids,
    tts_hidden_states,
    tts_context,
    bridge_sequence_no,
    bridge_is_final,
    bridge_generation_id,
) = thinker.generate(
    inputs_or=[
        [
            prefill_len,
            kv_prefix_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb,
            joined_max_new_tokens,
            joined_sampling_params,
            joined_input_extra_infos,
        ],
        [
            prefill_len,
            kv_prefix_len,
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
    global_parameters=[thinker_history_info, thinker_kv_cache],
    load_balance=SessionLoadBalance(),
)

(
    audio_codes,
    sequence_no,
    is_final,
    frame_count,
    decoder_generation_id,
    decoder_context,
    decoder_checkpoint_metadata,
) = talker.generate(
    inputs=[
        tts_token_ids,
        tts_hidden_states,
        tts_context,
        bridge_sequence_no,
        bridge_is_final,
        bridge_generation_id,
    ],
    output_name_map={
        "generation_id": "decoder_generation_id",
        "decoder_metadata": "decoder_checkpoint_metadata",
    },
    global_parameters=[talker_history_info, talker_kv_cache],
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
        decoder_generation_id,
        decoder_context,
        decoder_checkpoint_metadata,
    ],
    input_name_map={
        "decoder_generation_id": "generation_id",
        "decoder_checkpoint_metadata": "decoder_metadata",
    },
    output_name_map={"sequence_no": "decoded_sequence_no"},
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs_or=[
        [output_text, output_tokens, step],
        [
            audio_parts,
            sample_rate,
            decoded_sequence_no,
            decoder_finish,
            decoder_metadata,
        ],
    ],
)
