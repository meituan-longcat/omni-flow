"""Vanilla OpenVLA: vision + one autoregressive LLM action-token decode."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance

vision_encoder = Role(launch_order=0)
action_decoder = Role(launch_order=0)
llm = Role(launch_order=1)
entry = Role(launch_order=2)
kv_cache = GlobalParameters()

input_request = Placeholder()
(
    full_text_ids,
    pad_token_id,
    hash_id,
    vit_image,
    modality_offset,
    modality_source_length,
    modality_count,
    request_step,
    max_new_tokens,
    vit_count,
    sampling_params,
    decode_context,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "openvla.parse_request",
            "class": "omni_flow.examples.openvla.role_impl.llm_request.OpenVLARequestParser",
            "source_role": "llm",
        },
    },
)

image_emb = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vit_image, hash_id]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

action_token_ids, decode_context_after_llm, inference_metadata = llm.generate(
    output_name_map={
        "token_ids": "action_token_ids",
        "decode_context": "decode_context_after_llm",
        "generation_metadata": "inference_metadata",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [image_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
        [
            full_text_ids,
            modality_count,
            request_step,
            max_new_tokens,
            vit_count,
            sampling_params,
            decode_context,
        ],
    ],
    activate_by_count={"image_emb": vit_count, "full_text_ids": 1},
    passthrough_keys={"sampling_params": {}, "decode_context": {}},
    config={"assemble_input": True, "kv_prefix_len": 0},
)

action_response = action_decoder.decode(
    inputs=[action_token_ids, decode_context_after_llm, inference_metadata],
    input_name_map={
        "action_token_ids": "action_payload",
        "decode_context_after_llm": "decode_context",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="predict_action", inputs=[input_request], wait_outputs=[action_response]
)
