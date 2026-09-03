"""SmolVLA: multimodal prefix prefill -> Action Expert flow matching.

All graph calls use Compute Flow's common role interfaces.  SmolVLA-specific
behavior is supplied by hooks on ``parse_request``, ``join_input``,
``generate`` and ``decode``; it is not encoded as a monolithic ``predict``.
"""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)


vision_encoder = Role(launch_order=0)
action_decoder = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)
kv_cache = GlobalParameters(recomputable=False)

input_request = Placeholder()

# The SmolVLA preprocess hook validates the observation, tokenizes the task,
# normalizes state and emits one frame per camera plus one request-control frame.
(
    full_text_ids,
    pad_token_id,
    hash_id,
    vit_image,
    modality_offset,
    modality_source_length,
    modality_count,
    normalized_state,
    language_attention_mask,
    state_hash_id,
    action_seed,
    diffusion_params,
    decode_context,
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

# LLM work, part 1: only the SmolVLM vision tower and connector.
image_emb = vision_encoder.encode(
    inputs_or=[[vit_image]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

# Assemble image + language + state in one join hook. Token embedding and
# state projection remain model-side SGLang work; no separate embedding graph
# node or model-specific KV object is exposed.
(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    multimodal_fill_mask,
    smolvla_state_rows,
    smolvla_state_mask,
    smolvla_attention_block_ids,
    smolvla_prefix_pad_mask,
    prefill_len,
    joined_kv_prefix_len,
    only_prefill,
    joined_decode_context,
    joined_action_seed,
    joined_diffusion_params,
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
            normalized_state,
            language_attention_mask,
            state_hash_id,
            modality_count,
            decode_context,
            action_seed,
            diffusion_params,
        ],
    ],
    activate_by_count={"image_emb": modality_count, "full_text_ids": 1},
    load_balance=SessionLoadBalance(),
    output_name_map={
        "joined_modality_mask": "multimodal_fill_mask",
        "kv_prefix_len": "joined_kv_prefix_len",
        "decode_context": "joined_decode_context",
        "action_seed": "joined_action_seed",
        "diffusion_params": "joined_diffusion_params",
    },
    passthrough_keys={
        "decode_context": {},
        "action_seed": {},
        "diffusion_params": {},
    },
)

# LLM work, part 3: one prefix forward.  This uses the standard generate ABI;
# only_prefill suppresses autoregressive decode.  Prefix K/V is published
# directly into the request's global ``kv_cache``; the graph carries only the
# length fence that becomes visible after the global-parameter write commits.
(prefill_kv_len, prefix_hash_ids, prefix_valid_mask,
 llm_decode_context, llm_action_seed, llm_diffusion_params) = llm.generate(
    inputs_or=[[
        joined_input_ids,
        joined_hash_ids,
        joined_emb,
        multimodal_fill_mask,
        smolvla_state_rows,
        smolvla_state_mask,
        smolvla_attention_block_ids,
        smolvla_prefix_pad_mask,
        prefill_len,
        joined_kv_prefix_len,
        only_prefill,
        joined_decode_context,
        joined_action_seed,
        joined_diffusion_params,
    ]],
    output_name_map={
        "kv_prefix_len": "prefill_kv_len",
        "decode_context": "llm_decode_context",
        "action_seed": "llm_action_seed",
        "diffusion_params": "llm_diffusion_params",
    },
    input_name_map={
        "joined_kv_prefix_len": "kv_prefix_len",
        "joined_decode_context": "decode_context",
        "joined_action_seed": "action_seed",
        "joined_diffusion_params": "diffusion_params",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

# Diffusion work: Gaussian initialization followed by num_steps Euler updates.
# Each update runs the Action Expert against the fixed VLM prefix KV.  The
# public interface is the modality-neutral Compute Flow ``generate`` method;
# the SmolVLA backend hook defines action-shaped inputs and outputs.
normalized_actions, decode_context_after_diffusion, inference_metadata = diffusion.generate(
    inputs_or=[
        [
            prefill_kv_len,
            prefix_hash_ids,
            prefix_valid_mask,
            llm_action_seed,
            llm_diffusion_params,
            llm_decode_context,
        ],
    ],
    input_name_map={
        "prefill_kv_len": "prefix_len",
        "prefix_hash_ids": "prefix_hash_ids",
        "prefix_valid_mask": "prefix_valid_mask",
        "llm_action_seed": "action_seed",
        "llm_diffusion_params": "diffusion_params",
        "llm_decode_context": "decode_context",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

# Deterministic decoder work: physical-dimension crop, optional ALOHA
# transform, action unnormalization and one-request/one-chunk response packing.
action_response = action_decoder.decode(
    inputs=[normalized_actions, decode_context_after_diffusion, inference_metadata],
    input_name_map={
        "normalized_actions": "action_payload",
        "decode_context_after_diffusion": "decode_context",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="predict_action",
    inputs=[input_request],
    wait_outputs=[action_response],
)
