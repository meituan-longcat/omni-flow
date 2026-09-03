"""Cosmos3 image/video understanding graph: ViT -> join_input -> AR decoder."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    RoleRef,
    SessionLoadBalance,
)

reasoner_history_info = GlobalParameters(equivalent="history_info")
reasoner_kv_cache = GlobalParameters(
    equivalent="kv_cache", recomputable=True,
)
reasoner_llm = Role(launch_order=0, needs_kv_pool_barrier=True)
vision_encoder = Role(launch_order=1)
entry = RoleRef()
input_request = Placeholder()

(
    request_step,
    pad_token_id,
    hash_id,
    image,
    video,
    modality_offset,
    modality_source_length,
    full_text_ids,
    modality_count,
    image_count,
    video_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = reasoner_llm.parse_request(
    inputs_or=[[input_request]], config={"join_mode": True}
)

(
    image_emb,
    input_deepstack_embeds,
    image_grid_thw,
    video_grid_thw,
    ext_input_ids,
    ext_hash_ids,
    ext_modality_offset,
    ext_modality_source_length,
) = (
    vision_encoder.encode(
        inputs_or=[
            [image, modality_offset, modality_source_length, pad_token_id, hash_id],
            [video, modality_offset, modality_source_length, pad_token_id, hash_id],
        ],
        batching_strategy=BatchingStrategy.DynamicBatching,
    )
)

(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    joined_modality_mask,
    input_deepstack_embeds_joined,
    qwen3_vl_mrope_positions,
    prefill_len,
    only_prefill,
    need_decode,
    joined_max_new_tokens,
    joined_sampling_params,
    joined_input_extra_infos,
) = reasoner_llm.join_input(
    inputs_or=[
        [
            image_emb.attr(device="accelerator"),
            input_deepstack_embeds.attr(device="accelerator"),
            video_grid_thw,
            ext_modality_offset,
            ext_modality_source_length,
            ext_input_ids,
            ext_hash_ids,
        ],
        [
            image_emb.attr(device="accelerator"),
            input_deepstack_embeds.attr(device="accelerator"),
            image_grid_thw,
            ext_modality_offset,
            ext_modality_source_length,
            ext_input_ids,
            ext_hash_ids,
        ],
        [
            full_text_ids,
            modality_count,
            image_count,
            video_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    activate_by_count={
        "image_grid_thw": image_count,
        "video_grid_thw": video_count,
        "full_text_ids": 1,
    },
    load_balance=SessionLoadBalance(),
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    input_name_map={
        "ext_modality_offset": "modality_offset",
        "ext_modality_source_length": "modality_source_length",
        "ext_input_ids": "pad_token_id",
        "ext_hash_ids": "hash_id",
    },
    output_name_map={
        "input_deepstack_embeds": "input_deepstack_embeds_joined",
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "input_extra_infos": "joined_input_extra_infos",
    },
)

output_text, output_tokens, step = reasoner_llm.reason(
    inputs_or=[
        [
            prefill_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb.attr(device="accelerator"),
            input_deepstack_embeds_joined.attr(device="accelerator"),
            qwen3_vl_mrope_positions,
            joined_max_new_tokens,
            joined_sampling_params,
            joined_input_extra_infos,
        ],
        [
            prefill_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb.attr(device="accelerator"),
            input_deepstack_embeds_joined.attr(device="accelerator"),
            qwen3_vl_mrope_positions,
            only_prefill,
            joined_input_extra_infos,
        ],
    ],
    input_name_map={
        "input_deepstack_embeds_joined": "input_deepstack_embeds",
        "joined_max_new_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
        "joined_input_extra_infos": "input_extra_infos",
    },
    global_parameters=[reasoner_history_info, reasoner_kv_cache],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="reason", inputs=[input_request], wait_outputs=[output_text, output_tokens, step]
)
