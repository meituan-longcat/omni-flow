"""Lance image generation/edit: encoder -> joined LLM prefill -> diffusion -> VAE."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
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
    modality_offset, modality_source_length,
    modality_count, request_step, max_new_tokens, diffusion_params,
    dynamic_input_ids, vit_count, vae_count, lance_modality_kinds_json,
    lance_encoder_request_json,
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

image_emb, vit_grid_thw = vision_encoder.encode(
    inputs_or=[[vit_image, lance_encoder_request_json]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
vae_emb, vae_spatial_shapes, vae_raw_latents = vae_encoder.encode(
    inputs_or=[[vae_image, lance_encoder_request_json]],
    input_name_map={"vae_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

prefill_len, only_prefill = llm.join_input(
    inputs_or=[
        [image_emb, vit_grid_thw, modality_offset, modality_source_length,
         pad_token_id, hash_id],
        [vae_emb, vae_spatial_shapes, modality_offset, modality_source_length,
         pad_token_id, hash_id],
        [full_text_ids, modality_count, request_step, max_new_tokens,
         lance_modality_kinds_json, vit_count, vae_count],
    ],
    activate_by_count={
        # ABC observes source wire names; input_name_map runs only after fire.
        "image_emb": vit_count,
        "vae_emb": vae_count,
        "full_text_ids": 1,
    },
    input_name_map={"vae_emb": "image_emb"},
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

prefill_kv_len = llm.generate(
    inputs_or=[[prefill_len, only_prefill]],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
    output_name_map={
        "kv_prefix_len": "prefill_kv_len",
    },
)

latent_handle, latents_summary, latents, decode_metadata_json = diffusion.generate_image(
    inputs_or=[
        [prefill_kv_len],
        [dynamic_input_ids],
        [diffusion_params],
        [vae_spatial_shapes],
        [vae_count],
    ],
    activate_by_count={
        "prefill_kv_len": 1,
        "dynamic_input_ids": 1,
        "diffusion_params": 1,
        "vae_spatial_shapes": vae_count,
    },
    input_name_map={
        "prefill_kv_len": "prefix_len",
        "dynamic_input_ids": "cond_input_ids",
        "vae_spatial_shapes": "edit_source_shapes",
    },
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

response_json = vae_decoder.decode(
    # The TP diffusion ranks each own the final latent.  Publish those device
    # allocations as one logical tensor so the decoder transport can select
    # its local replica instead of staging the latent through host memory.
    inputs=[latents.attr(device="accelerator"), decode_metadata_json],
    input_name_map={
        "latents": "latent",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
)
entry._graph_call(
    name="generate_image", inputs=[input_request],
    wait_outputs=[response_json, latents_summary],
)
