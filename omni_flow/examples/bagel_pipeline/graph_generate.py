"""BAGEL generation: one cond KV prefill, local diffusion CFG prefixes."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance

vision_encoder = Role(launch_order=0)
vae_encoder = Role(launch_order=0)
vae_decoder = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)
# Active graph/session locks still protect the condition while diffusion reads it.
kv_cache = GlobalParameters()

input_request = Placeholder()
(
    full_text_ids,
    pad_token_id,
    hash_id,
    vit_image,
    vae_image,
    vae_diffusion_params,
    modality_offset,
    modality_source_length,
    modality_count,
    request_step,
    max_new_tokens,
    diffusion_params,
    dynamic_input_ids,
    vit_count,
    vae_count,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "bagel.parse_request",
            "class": (
                "omni_flow.examples.bagel_pipeline.role_impl."
                "bagel_llm_request.BagelRequestParser"
            ),
            "source_role": "llm",
        },
    },
)

image_emb = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vit_image, hash_id]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
vae_latents, vae_spatial_shapes = vae_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vae_image, vae_diffusion_params, hash_id]],
    input_name_map={
        "vae_image": "image",
        "vae_diffusion_params": "diffusion_params",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
)
prefill_kv_len, input_start_len, joined_emb, joined_hash_ids, joined_input_ids, history_extra_metadata = (
    llm.generate(
        output_name_map={"kv_prefix_len": "prefill_kv_len"},
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
        inputs_or=[
            [image_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
            [
                vae_latents,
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
                vit_count,
                vae_count,
            ],
        ],
        input_name_map={"vae_latents": "image_emb"},
        activate_by_count={
            "image_emb": vit_count,
            "vae_latents": vae_count,
            "full_text_ids": 1,
        },
        config={
            "assemble_input": True,
            "sequence_output_fields": {
                "joined_emb": "joined_emb",
                "joined_input_ids": "joined_input_ids",
                "input_start_len": "input_start_len",
                "joined_hash_ids": "joined_hash_ids",
                "history_extra_metadata": "history_extra_metadata",
            },
        },
    )
)
latent_handle, latents_summary, latents, decode_metadata_json = (
    diffusion.generate_image(
        inputs_or=[
            [input_start_len, joined_input_ids, joined_hash_ids, joined_emb, history_extra_metadata],
            [prefill_kv_len],
            [dynamic_input_ids],
            [diffusion_params],
        ],
        activate_by_count={
            "joined_input_ids": 1,
            "prefill_kv_len": 1,
            "dynamic_input_ids": 1,
            "diffusion_params": 1,
        },
        input_name_map={
            "prefill_kv_len": "prefix_len",
            "dynamic_input_ids": "cond_input_ids",
        },
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
    )
)
response_json = vae_decoder.decode(
    inputs=[latents, decode_metadata_json],
    input_name_map={"latents": "latent"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)
entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[response_json, latents_summary],
)
