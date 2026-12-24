"""Lance t2v/i2v/video-edit graph owning the video service roles and KV pools."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParametersRef, Placeholder, RoleRef, SessionLoadBalance

# graph_image.py owns the shared roles and global parameter pools.  The video
# graph binds to those names so image/video requests can coexist in one service
# without loading a second LLM/diffusion pair.
vision_encoder = RoleRef()
vae_encoder = RoleRef()
vae_decoder = RoleRef()
llm = RoleRef()
diffusion = RoleRef()
entry = RoleRef()
kv_cache = GlobalParametersRef()

input_request = Placeholder()
(
    full_text_ids,
    pad_token_id,
    hash_id,
    vit_image,
    vae_image,
    modality_offset,
    modality_source_length,
    modality_count,
    request_step,
    max_new_tokens,
    diffusion_params,
    dynamic_input_ids,
    vit_count,
    vae_count,
    lance_modality_kinds_json,
    lance_encoder_request_json,
    init_vae_count,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "lance.parse_request",
            "class": (
                "omni_flow.examples.lance_pipeline.role_impl."
                "sglang_backend_request.LanceRequestParser"
            ),
            "source_role": "llm",
        },
    },
)

image_emb, vit_grid_thw = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vit_image, lance_encoder_request_json, hash_id]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
vae_emb, vae_spatial_shapes, vae_raw_latents = vae_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vae_image, lance_encoder_request_json, hash_id]],
    input_name_map={"vae_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)


(
    prefill_kv_len,
    input_start_len,
    joined_emb,
    joined_hash_ids,
    joined_input_ids,
    lance_forward_position_ids,
    lance_modality_codes,
    history_extra_metadata,
) = llm.generate(
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    output_name_map={"kv_prefix_len": "prefill_kv_len"},
    inputs_or=[
        [
            image_emb,
            vit_grid_thw,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            vae_emb,
            vae_spatial_shapes,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            modality_count,
            request_step,
            max_new_tokens,
            lance_modality_kinds_json,
            vit_count,
            vae_count,
        ],
    ],
    activate_by_count={
        "image_emb": vit_count,
        "vae_emb": vae_count,
        "full_text_ids": 1,
    },
    input_name_map={"vae_emb": "image_emb"},
    config={
        "assemble_input": True,
        "sequence_output_fields": {
            "input_start_len": "input_start_len",
            "lance_modality_codes": "lance_modality_codes",
            "joined_emb": "joined_emb",
            "joined_input_ids": "joined_input_ids",
            "lance_forward_position_ids": "lance_forward_position_ids",
            "joined_hash_ids": "joined_hash_ids",
            "history_extra_metadata": "history_extra_metadata",
        },
    },
)

latent_handle, latents_summary, latents, decode_metadata_json = (
    diffusion.generate_image(
        inputs_or=[
            [
                input_start_len,
                joined_input_ids,
                joined_hash_ids,
                joined_emb,
                lance_modality_codes,
                lance_forward_position_ids,
                history_extra_metadata,
            ],
            [prefill_kv_len],
            [dynamic_input_ids],
            [diffusion_params],
            [vae_spatial_shapes],
            [vae_raw_latents],
            # Dynamic count fields must be direct call inputs (Hunyuan contract).
            [vae_count],
            [init_vae_count],
        ],
        activate_by_count={
            "joined_input_ids": 1,
            "prefill_kv_len": 1,
            "dynamic_input_ids": 1,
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
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
    )
)

response_json = vae_decoder.decode(
    inputs=[latents, decode_metadata_json],
    input_name_map={
        "latents": "latent",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
)
entry._graph_call(
    name="generate_video",
    inputs=[input_request],
    wait_outputs=[response_json, latents_summary],
)
