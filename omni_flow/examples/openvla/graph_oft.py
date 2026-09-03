"""OpenVLA-OFT default path: one VLM forward -> parallel L1 action head.

The default OFT checkpoint does not run a diffusion loop.  Hidden-state
publication is an LLM backend hook on the common ``generate`` interface; the
learned L1 head is an action-decoder hook.
"""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    Placeholder,
    Role,
    SessionLoadBalance,
)


vision_encoder = Role(launch_order=0)
action_decoder = Role(launch_order=0)
llm = Role(launch_order=1)
entry = Role(launch_order=2)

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
    normalized_proprio,
    proprio_hash_id,
    action_token_mask,
    sampling_params,
    decode_context,
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

# VLM vision tower and multimodal projector.
image_emb = vision_encoder.encode(
    inputs_or=[[vit_image]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
# Insert image patches, the normalized proprio token and all action
# placeholders.  Unlike SmolVLA, OFT does not need a reusable prefix KV:
# the complete multimodal sequence is consumed by one fully bidirectional LLM
# forward, matching the OFT training-time attention contract.
(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    multimodal_fill_mask,
    openvla_zero_token_mask,
    joined_action_token_mask,
    openvla_proprio_rows,
    openvla_proprio_mask,
    openvla_oft_attention_block_ids,
    prefill_len,
    kv_prefix_len,
    joined_max_new_tokens,
    need_decode,
    joined_sampling_params,
    joined_decode_context,
) = llm.join_input(
    inputs_or=[
        [
            image_emb,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            normalized_proprio,
            proprio_hash_id,
            action_token_mask,
            modality_count,
            request_step,
            max_new_tokens,
            sampling_params,
            vit_count,
            decode_context,
        ],
    ],
    activate_by_count={"image_emb": vit_count, "full_text_ids": 1},
    output_name_map={
        "joined_modality_mask": "multimodal_fill_mask",
        "openvla_action_token_mask": "joined_action_token_mask",
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "decode_context": "joined_decode_context",
    },
    passthrough_keys={"sampling_params": {}, "decode_context": {}},
    load_balance=SessionLoadBalance(),
)

# One LLM forward only.  ``joined_action_token_mask`` selects the official
# 56-position OFT feature window (8 actions * 7 axes) from the final layer.
action_features, decode_context_after_llm, inference_metadata = llm.generate(
    inputs_or=[[
        joined_input_ids,
        joined_hash_ids,
        joined_emb,
        multimodal_fill_mask,
        openvla_zero_token_mask,
        openvla_proprio_rows,
        openvla_proprio_mask,
        openvla_oft_attention_block_ids,
        prefill_len,
        kv_prefix_len,
        joined_max_new_tokens,
        need_decode,
        joined_sampling_params,
        joined_action_token_mask,
        joined_decode_context,
    ]],
    output_name_map={
        "hidden_states": "action_features",
        "decode_context": "decode_context_after_llm",
        "generation_metadata": "inference_metadata",
    },
    input_name_map={
        "joined_action_token_mask": "openvla_action_token_mask",
        "joined_max_new_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
        "joined_decode_context": "decode_context",
    },
    load_balance=SessionLoadBalance(),
)

# Learned decoder work: L1 MLP -> [B,H,D], then deterministic unnormalization.
action_response = action_decoder.decode(
    inputs=[action_features, decode_context_after_llm, inference_metadata],
    input_name_map={
        "action_features": "action_payload",
        "decode_context_after_llm": "decode_context",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="predict_action",
    inputs=[input_request],
    wait_outputs=[action_response],
)
