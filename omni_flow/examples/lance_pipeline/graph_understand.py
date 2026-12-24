"""Lance understanding: ViT encoder -> joined native SGLang language route."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParametersRef, Placeholder, RoleRef, SessionLoadBalance

vision_encoder = RoleRef()
llm = RoleRef()
entry = RoleRef()
kv_cache = GlobalParametersRef()

input_request = Placeholder()
(
    full_text_ids,
    pad_token_id,
    hash_id,
    vit_image,
    modality_offset,
    modality_source_length,
    modality_count,
    vit_count,
    request_step,
    max_new_tokens,
    sampling_params,
    lance_modality_kinds_json,
    lance_encoder_request_json,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "lance.parse_request",
            "class": (
                "omni_flow.examples.lance_pipeline.role_impl."
                "sglang_backend_request.LanceRequestParser"
            ),
            "source_role": "llm",
        },
    },
)

image_emb, vit_grid_thw = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vit_image, lance_encoder_request_json, hash_id]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)


output_text, output_tokens, step = llm.generate(
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            image_emb,
            vit_grid_thw,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            modality_count,
            request_step,
            max_new_tokens,
            sampling_params,
            lance_modality_kinds_json,
            vit_count,
        ],
    ],
    activate_by_count={"image_emb": vit_count, "full_text_ids": 1},
    passthrough_keys={"sampling_params": {}},
    config={"assemble_input": True},
)
entry._graph_call(
    name="understand",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
