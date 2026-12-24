"""SmolVLA: multimodal prefix prefill -> Action Expert flow matching.

All graph calls use Compute Flow's common role interfaces.  SmolVLA-specific
behavior is supplied by hooks on ``parse_request``, ``generate``,
``generate`` and ``decode``; it is not encoded as a monolithic ``predict``.
"""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance

vision_encoder = Role(launch_order=0)
action_decoder = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)
kv_cache = GlobalParameters()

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
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "smolvla.parse_request",
            "class": "omni_flow.examples.smolvla.role_impl.llm_request.SmolVLARequestParser",
            "source_role": "llm",
        },
    },
)

# LLM work, part 1: only the SmolVLM vision tower and connector.
image_emb = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vit_image, hash_id]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

# Assemble image + language + state in one join hook. Token embedding and
# state projection remain model-side SGLang work; no separate embedding graph
# node or model-specific KV object is exposed.

# LLM work, part 3: one prefix forward.  This uses the standard generate ABI;
# only_prefill suppresses autoregressive decode.  Prefix K/V is published
# directly into the request's global ``kv_cache``; the graph carries only the
# length fence that becomes visible after the global-parameter write commits.
(
    prefill_kv_len,
    prefix_page_ids,
    prefix_valid_mask,
    llm_decode_context,
    llm_action_seed,
    llm_diffusion_params,
) = llm.generate(
    output_name_map={
        "kv_prefix_len": "prefill_kv_len",
        "decode_context": "llm_decode_context",
        "action_seed": "llm_action_seed",
        "diffusion_params": "llm_diffusion_params",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [image_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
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
    config={"assemble_input": True, "as_llm_prefill": True, "only_prefill": True, "kv_prefix_len": 0},
)

# Diffusion work: Gaussian initialization followed by num_steps Euler updates.
# Each update runs the Action Expert against the fixed VLM prefix KV.  The
# public interface is the modality-neutral Compute Flow ``generate`` method;
# the SmolVLA backend hook defines action-shaped inputs and outputs.
normalized_actions, decode_context_after_diffusion, inference_metadata = (
    diffusion.generate(
        inputs_or=[
            [
                prefill_kv_len,
                prefix_page_ids,
                prefix_valid_mask,
                llm_action_seed,
                llm_diffusion_params,
                llm_decode_context,
            ],
        ],
        input_name_map={
            "prefill_kv_len": "prefix_len",
            "prefix_page_ids": "prefix_page_ids",
            "prefix_valid_mask": "prefix_valid_mask",
            "llm_action_seed": "action_seed",
            "llm_diffusion_params": "diffusion_params",
            "llm_decode_context": "decode_context",
        },
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
    )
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
