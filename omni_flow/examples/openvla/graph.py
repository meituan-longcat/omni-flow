"""Vanilla OpenVLA: vision + one autoregressive LLM action-token decode."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)

vision_encoder = Role(launch_order=0)
action_decoder = Role(launch_order=0)
llm = Role(launch_order=1)
entry = Role(launch_order=2)
kv_cache = GlobalParameters(recomputable=True)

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
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

image_emb = vision_encoder.encode(
    inputs_or=[[vit_image]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    multimodal_fill_mask,
    prefill_len,
    kv_prefix_len,
    joined_max_new_tokens,
    need_decode,
    joined_sampling_params,
    joined_decode_context,
) = llm.join_input(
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
    output_name_map={
        "joined_modality_mask": "multimodal_fill_mask",
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "decode_context": "joined_decode_context",
    },
    passthrough_keys={"sampling_params": {}, "decode_context": {}},
    load_balance=SessionLoadBalance(),
)

action_token_ids, decode_context_after_llm, inference_metadata = llm.generate(
    inputs_or=[[
        joined_input_ids,
        joined_hash_ids,
        joined_emb,
        multimodal_fill_mask,
        prefill_len,
        kv_prefix_len,
        joined_max_new_tokens,
        need_decode,
        joined_sampling_params,
        joined_decode_context,
    ]],
    output_name_map={
        "token_ids": "action_token_ids",
        "decode_context": "decode_context_after_llm",
        "generation_metadata": "inference_metadata",
    },
    input_name_map={
        "joined_sampling_params": "sampling_params",
        "joined_decode_context": "decode_context",
        "joined_max_new_tokens": "max_new_tokens",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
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

entry._graph_call(name="predict_action", inputs=[input_request], wait_outputs=[action_response])
