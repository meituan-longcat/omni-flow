"""Qwen3-VL split-tower graph, following llama_moe_asr/graph.py."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, GlobalParameters, Placeholder, Role, SessionLoadBalance, BatchingStrategy

kv_cache = GlobalParameters(equivalent="kv_cache")
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
vision_encoder = Role(launch_order=0)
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
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "entry.parse_multimodal_request",
            "class": "omni_flow.compute_flow.entry.preprocess.runtime.RequestParser",
            "source_role": "llm",
        },
    },
)

# The framework may dynamically batch concurrent image/video frames here.
# Qwen3-VL packs variable grids and executes one ViT forward for the batch.
(
    image_emb, input_deepstack_embeds, image_grid_thw, video_grid_thw,
    modality_token_ids, modality_source_context,
) = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[image, hash_id], [video, hash_id]],
    batching_strategy=BatchingStrategy.DynamicBatching,
)


output_text, output_tokens, step = llm.generate(
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            image_emb,
            input_deepstack_embeds,
            video_grid_thw,
            modality_token_ids,
            modality_source_context,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            image_emb,
            input_deepstack_embeds,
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
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    config={"assemble_input": True},
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
