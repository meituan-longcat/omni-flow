"""Qwen3-VL split-tower graph, following llama_moe_asr/graph.py."""

from omni_flow.control_flow.graph.graph_define import (
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
    BatchingStrategy,
)

kv_cache = GlobalParameters(equivalent="kv_cache", recomputable=True)
llm = Role(launch_order=0)
vision_encoder = Role(launch_order=1)
entry = Role(launch_order=2)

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
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

# The framework may dynamically batch concurrent image/video frames here.
# Qwen3-VL packs variable grids and executes one ViT forward for the batch.
image_emb, input_deepstack_embeds, image_grid_thw, video_grid_thw = vision_encoder.encode(
    inputs_or=[[image], [video]],
    batching_strategy=BatchingStrategy.DynamicBatching,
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
) = llm.join_input(
    inputs_or=[
        [
            image_emb.attr(device="accelerator"),
            input_deepstack_embeds.attr(device="accelerator"),
            video_grid_thw,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            image_emb.attr(device="accelerator"),
            input_deepstack_embeds.attr(device="accelerator"),
            image_grid_thw,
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
    output_name_map={
        "input_deepstack_embeds": "input_deepstack_embeds_joined",
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "input_extra_infos": "joined_input_extra_infos",
    },
)

output_text, output_tokens, step = llm.generate(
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
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
