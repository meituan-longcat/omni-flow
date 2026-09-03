"""Lance understanding: ViT encoder -> joined native SGLang language route."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParametersRef,
    Placeholder,
    RoleRef,
    SessionLoadBalance,
)

vision_encoder = RoleRef()
llm = RoleRef()
entry = RoleRef()
history_info = GlobalParametersRef()
kv_cache = GlobalParametersRef()

input_request = Placeholder()
(
    full_text_ids, pad_token_id, hash_id, vit_image, modality_offset,
    modality_source_length, modality_count, vit_count, request_step,
    max_new_tokens, sampling_params,
    lance_modality_kinds_json, lance_encoder_request_json,
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

image_emb, vit_grid_thw = vision_encoder.encode(
    inputs_or=[[vit_image, lance_encoder_request_json]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

(
    prefill_len, only_prefill, joined_sampling_params, joined_max_new_tokens,
) = llm.join_input(
    inputs_or=[
        [image_emb, vit_grid_thw, modality_offset, modality_source_length,
         pad_token_id, hash_id],
        [full_text_ids, modality_count, request_step, max_new_tokens,
         sampling_params, lance_modality_kinds_json,
         vit_count],
    ],
    activate_by_count={"image_emb": vit_count, "full_text_ids": 1},
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
    passthrough_keys={"sampling_params": {}},
    output_name_map={
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
    },
)

output_text, output_tokens, step = llm.generate(
    inputs_or=[
        [prefill_len, only_prefill],
        [prefill_len, joined_max_new_tokens, joined_sampling_params],
    ],
    input_name_map={
        "joined_max_new_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
    },
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)
entry._graph_call(
    name="understand", inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
