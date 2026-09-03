"""Qwen3-Omni: multimodal Thinker -> Talker -> streaming Code2Wav.

Thinker and Talker own independent ``history_info``/``kv_cache`` resources.
Both retain the caller's session ID; physical resource names isolate their
incompatible layouts. The cross-model contract stays expanded in the graph
instead of hiding behind an opaque bridge payload.
"""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)


# Thinker and Talker are different autoregressive models. Their history and KV
# layouts are incompatible, so ownership is explicit at graph level. The
# equivalent names retain the canonical compute-flow history/KV protocol while
# the graph resource names isolate allocation, subscription and preload.
thinker_history_info = GlobalParameters(equivalent="history_info")
thinker_kv_cache = GlobalParameters(
    equivalent="kv_cache", recomputable=True,
)
# Accept-layer rows are needed by Talker even when Thinker skips cached prefix
# computation.  Keep them in their own session-paged resource so the regular
# input history layout and the model-specific bridge layout remain independent.
thinker_bridge_history = GlobalParameters(equivalent="bridge_history")
talker_history_info = GlobalParameters(equivalent="history_info")
talker_kv_cache = GlobalParameters(
    equivalent="kv_cache", recomputable=True,
)

# Load small towers/vocoder before the AR roles size their KV pools.  The two
# AR roles participate in a same-device barrier when a colocated resource
# profile is selected.
vision_encoder = Role(launch_order=0)
audio_encoder = Role(launch_order=0)
audio_decoder = Role(launch_order=0)
thinker = Role(launch_order=1, needs_kv_pool_barrier=True)
# Build the two independent paged-KV pools in separate startup batches.  Their
# MemoryManager allocations are synchronous and can otherwise block a peer's
# fixed-timeout buffer discovery while both large engines initialize.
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
    audio_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = thinker.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "default_output_modalities": ["text", "audio"],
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
    inputs_or=[[image], [video]],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

audio_emb, audio_feature_lengths = audio_encoder.encode(
    inputs=[audio],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    joined_modality_mask,
    joined_deepstack_embeds,
    qwen3_omni_mrope_positions,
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
    passthrough_keys={
        "sampling_params": {},
        "input_extra_infos": {},
    },
    output_name_map={
        "input_deepstack_embeds": "joined_deepstack_embeds",
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "input_extra_infos": "joined_input_extra_infos",
    },
    global_parameters=[thinker_history_info],
    load_balance=SessionLoadBalance(),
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
    talker_input_ids,
    bridge_sequence_no,
    bridge_is_final,
    bridge_generation_id,
    talker_max_new_tokens,
    talker_sampling_params,
    talker_input_extra_infos,
) = thinker.generate(
    inputs_or=[
        [
            prefill_len,
            kv_prefix_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb,
            joined_modality_mask,
            joined_deepstack_embeds,
            qwen3_omni_mrope_positions,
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
            joined_modality_mask,
            joined_deepstack_embeds,
            qwen3_omni_mrope_positions,
            only_prefill,
            joined_input_extra_infos,
        ],
    ],
    input_name_map={
        "joined_deepstack_embeds": "input_deepstack_embeds",
        "joined_max_new_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
        "joined_input_extra_infos": "input_extra_infos",
    },
    global_parameters=[
        thinker_history_info,
        thinker_kv_cache,
        thinker_bridge_history,
    ],
    load_balance=SessionLoadBalance(),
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
    # ``generate`` is the complete Thinker -> Talker adapter. On its first
    # bridge chunk it invokes the common process.join_input internally to
    # commit typed Thinker/token/codec/mRoPE rows to talker_history_info;
    # later chunks resume the same session's history/KV and run one bounded
    # decode. Keeping that model-local transition here avoids a graph-wide
    # merge mode or a second Qwen-only public interface.
    inputs=[
        talker_prompt_ids,
        talker_prompt_hidden_states,
        talker_prompt_mrope_positions,
        talker_input_ids,
        bridge_sequence_no,
        bridge_is_final,
        bridge_generation_id,
        talker_max_new_tokens,
        talker_sampling_params,
        talker_input_extra_infos,
    ],
    # The common TTS backend emits ``decoder_metadata``.  Keep the local name
    # distinct from audio_decoder's output metadata, but map it explicitly so
    # the decoder's seven-field AND input group can actually become ready.
    output_name_map={"decoder_metadata": "codec_decoder_metadata"},
    global_parameters=[talker_history_info, talker_kv_cache],
    # Each bridge chunk is one bounded Talker generation. Session ordering
    # makes history_info/KV the handoff between chunks; no activation stays
    # live while a following Thinker chunk is delivered.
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
