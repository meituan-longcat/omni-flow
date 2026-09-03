"""BAGEL generation: one cond KV prefill, local diffusion CFG prefixes."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance,
)

vision_encoder = Role(launch_order=0)
vae_encoder = Role(launch_order=0)
vae_decoder = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)
history_info = GlobalParameters()
kv_cache = GlobalParameters(recomputable=False)

input_request = Placeholder()
(
    full_text_ids, pad_token_id, hash_id, vit_image, vae_image,
    vae_diffusion_params, modality_offset, modality_source_length,
    modality_count, request_step, max_new_tokens, diffusion_params,
    dynamic_input_ids, vit_count, vae_count,
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

image_emb = vision_encoder.encode(
    inputs_or=[[vit_image]], input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
vae_latents, vae_spatial_shapes = vae_encoder.encode(
    inputs_or=[[vae_image, vae_diffusion_params]],
    input_name_map={
        "vae_image": "image", "vae_diffusion_params": "diffusion_params",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
)
prefill_len, only_prefill = llm.join_input(
    inputs_or=[
        [image_emb, modality_offset, modality_source_length,
         pad_token_id, hash_id],
        [vae_latents, modality_offset, modality_source_length,
         pad_token_id, hash_id],
        [full_text_ids, modality_count, request_step, max_new_tokens,
         vit_count, vae_count],
    ],
    input_name_map={"vae_latents": "image_emb"},
    # Count graph-wire names before input_name_map adapts the forward ABI.
    activate_by_count={
        "image_emb": vit_count,
        "vae_latents": vae_count,
        "full_text_ids": 1,
    },
    global_parameters=[history_info], load_balance=SessionLoadBalance(),
)
prefill_kv_len = llm.generate(
    inputs_or=[[prefill_len, only_prefill]],
    output_name_map={"kv_prefix_len": "prefill_kv_len"},
    global_parameters=[history_info, kv_cache], load_balance=SessionLoadBalance(),
)
latent_handle, latents_summary, latents, decode_metadata_json = diffusion.generate_image(
    inputs_or=[
        [prefill_kv_len], [dynamic_input_ids], [diffusion_params],
    ],
    activate_by_count={
        "prefill_kv_len": 1,
        "dynamic_input_ids": 1,
        "diffusion_params": 1,
    },
    input_name_map={
        "prefill_kv_len": "prefix_len",
        "dynamic_input_ids": "cond_input_ids",
    },
    global_parameters=[history_info, kv_cache], load_balance=SessionLoadBalance(),
)
response_json = vae_decoder.decode(
    inputs=[latents, decode_metadata_json],
    input_name_map={"latents": "latent"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
entry._graph_call(
    name="send_request", inputs=[input_request],
    wait_outputs=[response_json, latents_summary],
)
