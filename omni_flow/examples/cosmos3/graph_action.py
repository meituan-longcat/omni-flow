"""Cosmos3 policy/inverse-dynamics graph returning a continuous action chunk."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParametersRef, Placeholder, Role, RoleRef, SessionLoadBalance
from omni_flow.examples.cosmos3.generator_prefix import build_generator_prefix

vae_encoder = RoleRef()
llm = RoleRef()
diffusion = RoleRef()
entry = RoleRef()
kv_cache = GlobalParametersRef()

# This decoder is action-specific and therefore owned by this graph.
action_decoder = Role(launch_order=0)

input_request = Placeholder()
(
    hash_id,
    condition_video,
    condition_video_count,
    condition_action,
    diffusion_params,
    prefix_kv_len,
    llm_diffusion_params,
    llm_decode_context,
    prefix_hash_ids,
    negative_input_ids_after_prefill,
) = build_generator_prefix(entry, llm, input_request, kv_cache)

condition_latents, condition_shape = vae_encoder.encode(
    inputs_or=[[condition_video, diffusion_params, hash_id]],
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    input_name_map={"condition_video": "video"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

normalized_actions, action_context, generation_metadata = diffusion.generate(
    inputs_or=[
        [
            prefix_kv_len,
            llm_diffusion_params,
            llm_decode_context,
            prefix_hash_ids,
            negative_input_ids_after_prefill,
        ],
        [condition_latents, condition_shape, condition_video_count],
    ],
    activate_by_count={"prefix_kv_len": 1, "condition_latents": condition_video_count},
    input_name_map={
        "prefix_kv_len": "prefix_len",
        "llm_diffusion_params": "diffusion_params",
        "llm_decode_context": "decode_context",
        "negative_input_ids_after_prefill": "negative_input_ids",
        "prefix_hash_ids": "prefix_hash_ids",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

action_response = action_decoder.decode(
    inputs=[normalized_actions, action_context, generation_metadata],
    input_name_map={
        "normalized_actions": "action_payload",
        "action_context": "decode_context",
        "generation_metadata": "inference_metadata",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="predict_action", inputs=[input_request], wait_outputs=[action_response]
)
