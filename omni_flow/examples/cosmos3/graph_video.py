"""Cosmos3 text/image-to-video graph with explicit AR and diffusion stages."""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParameters, Placeholder, Role, SessionLoadBalance
from omni_flow.examples.cosmos3.generator_prefix import build_generator_prefix

vae_encoder = Role(launch_order=0)
vae_decoder = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)

# The positive UND K/V is request-scoped and handed directly from the prefill
# actor to diffusion. Generated media is always explicit request/response data.
kv_cache = GlobalParameters()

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
    # The parser emits no condition_video frame for t2v, so this branch is
    # naturally dormant. Its count is consumed only by the downstream ABC
    # join, where an absent encoded condition must explicitly have threshold 0.
    inputs_or=[[condition_video, diffusion_params, hash_id]],
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    input_name_map={"condition_video": "video"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)

# GEN only: full-attention media queries read immutable UND K/V at every
# denoising step. Condition video is optional for t2v and mandatory for i2v.
(
    generated_latents,
    video_decode_context,
    generation_metadata,
) = diffusion.generate(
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
    activate_by_count={
        "prefix_kv_len": 1,
        "condition_latents": condition_video_count,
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
    name="generate_video", inputs=[input_request], wait_outputs=[video_response]
)
