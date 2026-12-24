"""Qwen3-Omni: multimodal Thinker -> Talker -> streaming Code2Wav.

Thinker and Talker own independent ``kv_cache`` resources (no ``history_info``).
Both retain the caller's session ID; physical resource names isolate their
incompatible layouts. The cross-model contract stays expanded in the graph
instead of hiding behind an opaque bridge payload.
"""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance

# Thinker and Talker are different autoregressive models. Their KV layouts are
# incompatible, so ownership is explicit at graph level. The equivalent names
# retain the canonical compute-flow KV protocol without history_info while the
# graph resource names isolate allocation, subscription and preload.
thinker_kv_cache = GlobalParameters(
    equivalent="kv_cache",
)
talker_kv_cache = GlobalParameters(
    equivalent="kv_cache",
)

# Load small towers/vocoder before the AR roles size their KV pools.  The two
# AR roles participate in a same-device barrier when a colocated resource
# profile is selected.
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
    audio_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "default_output_modalities": ['text', 'audio'],
        "request_parser": {
            "implementation": "qwen3_omni.parse_request",
            "class": (
                "omni_flow.examples.qwen3_omni.role_impl."
                "thinker_request.Qwen3OmniThinkerRequestParser"
            ),
            "source_role": "thinker",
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


# Every audio-enabled bridge frame exposes only request-varying state. Text
# token embeddings and fixed TTS BOS/EOS/PAD rows are loaded once by Talker.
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
    config={"assemble_input": True},
)

# Like Thinker, Talker receives and assembles its inputs inside generate.
# Each later text delta resumes from the preceding segment's committed seam.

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
    inputs=[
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
    # Text and audio are independent streaming branches. A flat
    # ``wait_outputs`` list is an AND group and would suppress text-only
    # frames while waiting for decoder fields that are intentionally absent.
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
