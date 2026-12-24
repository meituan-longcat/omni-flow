"""Cosmos3 forward-dynamics graph: image/video + action chunk -> video."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParametersRef, Placeholder, Role, RoleRef, SessionLoadBalance
from omni_flow.examples.cosmos3.generator_prefix import build_generator_prefix

vae_encoder = RoleRef()
vae_decoder = RoleRef()
llm = RoleRef()
diffusion = RoleRef()
entry = RoleRef()
kv_cache = GlobalParametersRef()
action_encoder = Role(launch_order=0)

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
action_latents, action_mask, action_domain_id, raw_action_dim = action_encoder.encode(
    inputs_or=[[condition_action, diffusion_params, hash_id]],
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    input_name_map={"condition_action": "action"},
    output_name_map={"action_emb": "action_latents"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

generated_latents, video_decode_context, generation_metadata = diffusion.generate(
    inputs_or=[
        [
            prefix_kv_len,
            llm_diffusion_params,
            llm_decode_context,
            prefix_hash_ids,
            negative_input_ids_after_prefill,
        ],
        [condition_latents, condition_shape],
        [
            action_latents,
            action_mask,
            action_domain_id,
            raw_action_dim,
        ],
    ],
    activate_by_count={
        "prefix_kv_len": 1,
        # Both modalities are mandatory in the forward-dynamics contract.
        # Dynamic count gates are reserved for genuinely optional branches.
        "condition_latents": 1,
        "action_latents": 1,
    },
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
video_response = vae_decoder.decode(
    inputs=[generated_latents, video_decode_context],
    input_name_map={
        "generated_latents": "latent",
        "video_decode_context": "decode_metadata_json",
    },
    output_name_map={"video_url": "video_response"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
entry._graph_call(
    name="forward_dynamics", inputs=[input_request], wait_outputs=[video_response]
)
