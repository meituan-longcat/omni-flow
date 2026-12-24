"""MiniCPM-o 4.5 split-tower multimodal understanding and speech graph.

The visual and audio towers are independent, dynamically batched Roles.  The
Thinker owns persistent input history and KV pages.  Its generated text hidden
states form an explicit handoff to the Talker, whose codec chunks are decoded
by request-owned Token2Wav state.
"""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance

# Thinker and Talker have independent cache ownership and incompatible tensor
# layouts. Distinct graph declarations make that boundary explicit. Compute
# operators use the canonical kv_cache protocol internally without history_info;
# the graph schema maps each capability to the corresponding physical name.
thinker_kv_cache = GlobalParameters(
    equivalent="kv_cache",
)
talker_kv_cache = GlobalParameters(
    equivalent="kv_cache",
)

vision_encoder = Role(launch_order=0)
audio_encoder = Role(launch_order=0)
audio_decoder = Role(launch_order=0)
thinker = Role(launch_order=1, needs_kv_pool_barrier=True)
# Both models load before either independent pool profiles free device memory.
# Page-count negotiation remains scoped to each graph KV resource.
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
    visual_count,
    audio_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "minicpmo.parse_request",
            "class": (
                "omni_flow.examples.minicpmo_4_5.role_impl."
                "thinker_request.MiniCPMO45ThinkerRequestParser"
            ),
            "source_role": "thinker",
        },
    },
    load_balance=SessionLoadBalance(),
)

image_emb = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[image, hash_id], [video, hash_id]],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

audio_emb = audio_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs=[audio, hash_id],
    batching_strategy=BatchingStrategy.DynamicBatching,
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
    global_parameters=[thinker_kv_cache],
    load_balance=SessionLoadBalance(),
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
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    config={"assemble_input": True},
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
    global_parameters=[talker_kv_cache],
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
