"""Cosmos3 image/video understanding graph: ViT -> generate -> AR decoder."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, RoleRef, SessionLoadBalance

reasoner_kv_cache = GlobalParameters(
    equivalent="kv_cache",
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
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "cosmos3.reasoner_parse_request",
            "class": (
                "omni_flow.examples.cosmos3.role_impl."
                "reasoner_llm_request.Cosmos3ReasonerRequestParser"
            ),
            "source_role": "reasoner_llm",
        },
    },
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
) = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[
        [image, modality_offset, modality_source_length, pad_token_id, hash_id],
        [video, modality_offset, modality_source_length, pad_token_id, hash_id],
    ],
    batching_strategy=BatchingStrategy.DynamicBatching,
)


output_text, output_tokens, step = reasoner_llm.generate(
    global_parameters=[reasoner_kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            image_emb,
            input_deepstack_embeds,
            video_grid_thw,
            ext_modality_offset,
            ext_modality_source_length,
            ext_input_ids,
            ext_hash_ids,
        ],
        [
            image_emb,
            input_deepstack_embeds,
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
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    input_name_map={
        "ext_modality_offset": "modality_offset",
        "ext_modality_source_length": "modality_source_length",
        "ext_input_ids": "pad_token_id",
        "ext_hash_ids": "hash_id",
    },
    config={"assemble_input": True},
)

entry._graph_call(
    name="reason",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
