"""Lance t2v/i2v/video-edit graph owning the video service roles and KV pools."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParametersRef,
    Placeholder,
    RoleRef,
    SessionLoadBalance,
)

# graph_image.py owns the shared roles and global parameter pools.  The video
# graph binds to those names so image/video requests can coexist in one service
# without loading a second LLM/diffusion pair.
vision_encoder = RoleRef()
vae_encoder = RoleRef()
vae_decoder = RoleRef()
llm = RoleRef()
diffusion = RoleRef()
entry = RoleRef()
history_info = GlobalParametersRef()
kv_cache = GlobalParametersRef()

input_request = Placeholder()
(
    full_text_ids, pad_token_id, hash_id, vit_image, vae_image,
    modality_offset, modality_source_length,
    modality_count, request_step, max_new_tokens, diffusion_params,
    dynamic_input_ids, vit_count, vae_count, lance_modality_kinds_json,
    lance_encoder_request_json, init_vae_count,
) = llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

image_emb, vit_grid_thw = vision_encoder.encode(
    inputs_or=[[vit_image, lance_encoder_request_json]], input_name_map={"vit_image": "image"},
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
        [prefill_kv_len], [dynamic_input_ids],
        [diffusion_params], [vae_spatial_shapes], [vae_raw_latents],
        # Dynamic count fields must be direct call inputs (Hunyuan contract).
        [vae_count], [init_vae_count],
    ],
    activate_by_count={
        "prefill_kv_len": 1, "dynamic_input_ids": 1,
        "diffusion_params": 1,
        # Official Lance edit generation derives its target grid from the
        # preprocessed reference.  Carry only the compact latent shape; the
        # reference latent itself remains part of the immutable KV prefix.
        "vae_spatial_shapes": vae_count,
        "vae_raw_latents": init_vae_count,
    },
    input_name_map={
        "prefill_kv_len": "prefix_len",
        "dynamic_input_ids": "cond_input_ids",
        "vae_spatial_shapes": "edit_source_shapes",
        "vae_raw_latents": "init_latents",
    },
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

response_json = vae_decoder.decode(
    inputs=[latents.attr(device="accelerator"), decode_metadata_json],
    input_name_map={
        "latents": "latent",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
)
entry._graph_call(
    name="generate_video", inputs=[input_request],
    wait_outputs=[response_json, latents_summary],
)
