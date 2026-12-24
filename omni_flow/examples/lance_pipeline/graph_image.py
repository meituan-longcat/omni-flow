"""Lance image generation/edit: encoder -> joined LLM prefill -> diffusion -> VAE."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance

vision_encoder = Role(launch_order=0)
vae_encoder = Role(launch_order=0)
vae_decoder = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)
# The LLM can build condition KV on a cold prefix. Diffusion consumers
# separately require their exact published prefix through native KV admission.
kv_cache = GlobalParameters()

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
            [vae_count],
        ],
        activate_by_count={
            "joined_input_ids": 1,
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
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
    )
)

response_json = vae_decoder.decode(
    # The TP diffusion ranks each own the final latent.  Publish those device
    # allocations as one logical tensor so the decoder transport can select
    # its local replica instead of staging the latent through host memory.
    inputs=[latents, decode_metadata_json],
    input_name_map={
        "latents": "latent",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
)
entry._graph_call(
    name="generate_image",
    inputs=[input_request],
    wait_outputs=[response_json, latents_summary],
)
